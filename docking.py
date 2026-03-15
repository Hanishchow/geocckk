"""
app/api/docking.py

Flask blueprint for GEOCK integration endpoints.

Routes:
  POST /api/docking/campaign/start       Start a parallel docking campaign
  GET  /api/docking/campaign/<id>        Poll campaign state
  POST /api/docking/campaign/<id>/stop   Stop a running campaign
  POST /api/docking/graph/write          Write one DockingRecord to Zep graph
  POST /api/docking/discovery/prepare    Build MiroFish project from docking results
  GET  /api/docking/health               Confirm GEOCK bridge is loaded

These endpoints slot alongside the existing /api/graph, /api/simulation,
/api/report blueprints — they do not modify those at all.
"""

from __future__ import annotations

import traceback
from flask import Blueprint, request, jsonify

from ..config import Config
from ..utils.logger import get_logger
from ..services.geock_bridge import (
    DockingCampaignRunner,
    DockingJob,
    ZepDockingWriter,
    DockingRecord,
    PoseRecord,
    DrugDiscoverySimulation,
    build_seed_text,
)

logger = get_logger("mirofish.api.docking")

docking_bp = Blueprint("docking", __name__)

# One shared runner per Flask process
_runner: DockingCampaignRunner | None = None


def _get_runner() -> DockingCampaignRunner:
    global _runner
    if _runner is None:
        weights_dir = getattr(Config, "GEOCK_WEIGHTS_DIR", "geock/weights/")
        _runner = DockingCampaignRunner(weights_dir=weights_dir)
    return _runner


# ──────────────────────────────────────────────────────────────────
# Health
# ──────────────────────────────────────────────────────────────────

@docking_bp.route("/health", methods=["GET"])
def health():
    """Confirm bridge is loaded; optionally check if GEOCK is importable."""
    try:
        from geock.engine import GEOCKEngine  # noqa
        geock_available = True
    except ImportError:
        geock_available = False

    return jsonify({
        "success": True,
        "geock_available": geock_available,
        "service": "MiroFish GEOCK Bridge",
    })


# ──────────────────────────────────────────────────────────────────
# Campaign
# ──────────────────────────────────────────────────────────────────

@docking_bp.route("/campaign/start", methods=["POST"])
def start_campaign():
    """
    Start a parallel docking campaign.

    Body (JSON):
    {
        "graph_id"    : "zep-uuid",           // required - Zep graph to write results
        "campaign_id" : "my-campaign",        // optional
        "n_workers"   : 4,                    // optional (default 4)
        "jobs": [
            {
                "job_id"        : "1ATP",
                "receptor_path" : "/data/rec/1atp.pdbqt",
                "ligand_path"   : "/data/lig/1atp.sdf",
                "n_torsions"    : 5,
                "seed"          : 42
            },
            ...
        ]
    }

    Response:
    { "success": true, "campaign_id": "...", "n_jobs": 285 }
    """
    body = request.get_json(force=True)
    if not body:
        return jsonify({"success": False, "error": "Empty request body"}), 400

    graph_id = body.get("graph_id")
    if not graph_id:
        return jsonify({"success": False, "error": "graph_id is required"}), 400

    raw_jobs = body.get("jobs", [])
    if not raw_jobs:
        return jsonify({"success": False, "error": "jobs list is empty"}), 400

    try:
        jobs = [
            DockingJob(
                job_id        = j["job_id"],
                receptor_path = j["receptor_path"],
                ligand_path   = j["ligand_path"],
                n_torsions    = j.get("n_torsions", 5),
                seed          = j.get("seed", 42),
            )
            for j in raw_jobs
        ]
    except (KeyError, TypeError) as e:
        return jsonify({"success": False, "error": f"Invalid job format: {e}"}), 400

    try:
        runner   = _get_runner()
        state    = runner.start_campaign(
            jobs         = jobs,
            graph_id     = graph_id,
            campaign_id  = body.get("campaign_id"),
            n_workers    = body.get("n_workers", 4),
            zep_api_key  = Config.ZEP_API_KEY,
        )
        return jsonify({
            "success":     True,
            "campaign_id": state.campaign_id,
            "n_jobs":      state.n_jobs,
            "status":      state.status.value,
        })
    except Exception:
        logger.error(traceback.format_exc())
        return jsonify({"success": False, "error": "Failed to start campaign"}), 500


@docking_bp.route("/campaign/<campaign_id>", methods=["GET"])
def get_campaign(campaign_id: str):
    """Poll campaign state."""
    runner = _get_runner()
    state  = runner.get_state(campaign_id)
    if not state:
        return jsonify({"success": False, "error": "Campaign not found"}), 404

    data = state.to_dict()
    # Truncate job list if large — frontend summary view
    data["jobs"] = data["jobs"][:50]
    return jsonify({"success": True, "data": data})


@docking_bp.route("/campaign/<campaign_id>/stop", methods=["POST"])
def stop_campaign(campaign_id: str):
    """Stop a running campaign."""
    runner = _get_runner()
    ok     = runner.stop_campaign(campaign_id)
    return jsonify({"success": ok, "campaign_id": campaign_id})


# ──────────────────────────────────────────────────────────────────
# Single record write
# ──────────────────────────────────────────────────────────────────

@docking_bp.route("/graph/write", methods=["POST"])
def write_docking_record():
    """
    Write one docking result to an existing Zep graph.

    Body (JSON):
    {
        "graph_id"     : "zep-uuid",
        "job_id"       : "1ATP",
        "receptor_name": "1atp",
        "ligand_name"  : "lig01",
        "pocket_center": [12.5, -3.2, 8.1],
        "box_size"     : [20, 20, 20],
        "n_torsions"   : 5,
        "best_score"   : -9.4,
        "best_vina"    : -8.8,
        "runtime_s"    : 12.3,
        "top_poses"    : [
            { "rank":1, "vina_score":-8.8, "ensemble_score":-9.4,
              "hopfield_bonus":0.3, "translation":[12.5,-3.2,8.1], "n_torsions":5 }
        ],
        "baseline_score": -8.0   // optional Vina baseline for comparison text
    }
    """
    body = request.get_json(force=True)
    if not body:
        return jsonify({"success": False, "error": "Empty body"}), 400

    graph_id = body.get("graph_id")
    if not graph_id:
        return jsonify({"success": False, "error": "graph_id required"}), 400

    try:
        poses = [
            PoseRecord(
                rank           = p["rank"],
                vina_score     = p["vina_score"],
                ensemble_score = p["ensemble_score"],
                hopfield_bonus = p.get("hopfield_bonus", 0.0),
                translation    = tuple(p.get("translation", [0,0,0])),
                n_torsions     = p.get("n_torsions", 0),
            )
            for p in body.get("top_poses", [])
        ]

        record = DockingRecord(
            job_id         = body["job_id"],
            receptor_name  = body["receptor_name"],
            ligand_name    = body["ligand_name"],
            pocket_center  = tuple(body.get("pocket_center", [0,0,0])),
            box_size       = tuple(body.get("box_size", [20,20,20])),
            n_torsions     = body.get("n_torsions", 0),
            top_poses      = poses,
            best_score     = body["best_score"],
            best_vina      = body.get("best_vina", body["best_score"]),
            runtime_s      = body.get("runtime_s", 0.0),
            used_attention_vae  = body.get("used_attention_vae", False),
            used_contrastive    = body.get("used_contrastive", False),
            used_pocket_gnn     = body.get("used_pocket_gnn", False),
            used_auto_detect    = body.get("used_auto_detect", False),
        )

        writer = ZepDockingWriter(zep_api_key=Config.ZEP_API_KEY)
        writer.write_record(
            graph_id       = graph_id,
            record         = record,
            baseline_score = body.get("baseline_score"),
        )

        return jsonify({"success": True, "job_id": record.job_id})

    except (KeyError, TypeError, ValueError) as e:
        return jsonify({"success": False, "error": f"Bad request: {e}"}), 400
    except Exception:
        logger.error(traceback.format_exc())
        return jsonify({"success": False, "error": "Write failed"}), 500


# ──────────────────────────────────────────────────────────────────
# Discovery simulation preparation
# ──────────────────────────────────────────────────────────────────

@docking_bp.route("/discovery/prepare", methods=["POST"])
def prepare_discovery_simulation():
    """
    Build a MiroFish project from GEOCK docking results, ready to run.

    Body (JSON):
    {
        "project_name"       : "CDK2 inhibitor campaign",
        "disease_context"    : "CDK2 is overexpressed in 80% of breast cancers",
        "competing_compounds": ["palbociclib", "ribociclib"],
        "regulatory_context" : "FDA Fast Track designation is likely for CDK2 inhibitors",
        "n_agents"           : 30,
        "n_rounds"           : 20,
        "records": [
            {
                "job_id"       : "compound_1",
                "receptor_name": "CDK2",
                "ligand_name"  : "compound_1",
                "pocket_center": [12.5, -3.2, 8.1],
                "box_size"     : [20, 20, 20],
                "n_torsions"   : 5,
                "top_poses"    : [],
                "best_score"   : -9.4,
                "best_vina"    : -8.8,
                "runtime_s"    : 12.3
            }
        ]
    }

    Response:
    {
        "success": true,
        "project_id": "proj_abc123",
        "graph_id": "zep-uuid",
        "simulation_requirement": "预测任务: ...",
        "report_requirement": "基于 compound_1 ...",
        "next_step": "POST /api/simulation/create with project_id and graph_id"
    }
    """
    body = request.get_json(force=True)
    if not body:
        return jsonify({"success": False, "error": "Empty body"}), 400

    required = ["project_name", "disease_context", "records"]
    for field in required:
        if not body.get(field):
            return jsonify({"success": False, "error": f"{field} is required"}), 400

    try:
        records = []
        for r in body["records"]:
            poses = [
                PoseRecord(
                    rank           = p.get("rank", 1),
                    vina_score     = p.get("vina_score", 0),
                    ensemble_score = p.get("ensemble_score", 0),
                    hopfield_bonus = p.get("hopfield_bonus", 0),
                    translation    = tuple(p.get("translation", [0,0,0])),
                    n_torsions     = p.get("n_torsions", 0),
                )
                for p in r.get("top_poses", [])
            ]
            records.append(DockingRecord(
                job_id        = r["job_id"],
                receptor_name = r["receptor_name"],
                ligand_name   = r["ligand_name"],
                pocket_center = tuple(r.get("pocket_center", [0,0,0])),
                box_size      = tuple(r.get("box_size", [20,20,20])),
                n_torsions    = r.get("n_torsions", 0),
                top_poses     = poses,
                best_score    = r["best_score"],
                best_vina     = r.get("best_vina", r["best_score"]),
                runtime_s     = r.get("runtime_s", 0.0),
            ))

        sim = DrugDiscoverySimulation(zep_api_key=Config.ZEP_API_KEY)
        params = sim.prepare_from_docking(
            records             = records,
            disease_context     = body["disease_context"],
            project_name        = body["project_name"],
            competing_compounds = body.get("competing_compounds"),
            regulatory_context  = body.get("regulatory_context"),
            n_agents            = body.get("n_agents", 30),
            n_rounds            = body.get("n_rounds", 20),
        )

        best = min(records, key=lambda r: r.best_score)
        report_req = DrugDiscoverySimulation.suggest_report_requirement(
            lead_compound = best.ligand_name,
            target_name   = best.receptor_name,
            best_score    = best.best_score,
        )

        return jsonify({
            "success":               True,
            "project_id":            params.project_id,
            "graph_id":              params.graph_id,
            "simulation_requirement": params.simulation_requirement,
            "report_requirement":    report_req,
            "next_step": (
                f"POST /api/simulation/create with "
                f"project_id={params.project_id} graph_id={params.graph_id}"
            ),
        })

    except (KeyError, TypeError) as e:
        return jsonify({"success": False, "error": f"Bad request: {e}"}), 400
    except Exception:
        logger.error(traceback.format_exc())
        return jsonify({"success": False, "error": "Preparation failed"}), 500


# ──────────────────────────────────────────────────────────────────
# Scout endpoint — query PDB + ChEMBL before docking
# ──────────────────────────────────────────────────────────────────

@docking_bp.route('/scout', methods=['POST'])
def scout_compound():
    """
    Query RCSB PDB and ChEMBL for known data about a receptor-ligand pair.
    Returns immediately if cached; otherwise makes live API calls.

    Body (JSON):
    {
        "receptor_name" : "CDK2",
        "ligand_name"   : "staurosporine",
        "force_refresh" : false
    }

    Response:
    {
        "success": true,
        "data": {
            "guidance_mode": "fully_guided",
            "pocket_center": [12.5, -3.2, 8.1],
            "box_size":      [16.0, 15.0, 15.0],
            "n_torsions":    10,
            "expected_score_min": -12.9,
            "expected_score_max": -8.9,
            "pdb_id":        "1ATP",
            "resolution_ang": 1.9,
            "n_crystals":    3,
            "n_affinities":  8,
            "scout_summary":  "...",
            "errors":         []
        }
    }
    """
    body = request.get_json(force=True) or {}

    receptor = body.get('receptor_name', '').strip()
    ligand   = body.get('ligand_name',   '').strip()
    refresh  = body.get('force_refresh', False)

    if not receptor or not ligand:
        return jsonify({'success': False,
                        'error': 'receptor_name and ligand_name are required'}), 400

    try:
        from ..services.geock_bridge.web_scout import WebScout
        from ..services.geock_bridge.guided_dock import build_guidance

        scout  = WebScout()
        result = scout.scout(receptor, ligand, force_refresh=refresh)
        pkg    = build_guidance(result)

        data = {
            'guidance_mode':      pkg.mode.value,
            'pocket_center':      list(pkg.pocket_center) if pkg.pocket_center else None,
            'box_size':           list(pkg.box_size)      if pkg.box_size      else None,
            'n_torsions':         pkg.n_torsions,
            'expected_score_min': pkg.expected_score_min,
            'expected_score_max': pkg.expected_score_max,
            'pdb_id':             pkg.pdb_id,
            'resolution_ang':     pkg.resolution_ang,
            'pchembl_best':       pkg.pchembl_best,
            'n_crystals':         len(result.crystal_structures),
            'n_affinities':       len(result.affinity_records),
            'scout_summary':      result.summary(),
            'scouted_at':         result.scouted_at,
            'errors':             result.errors,
        }
        return jsonify({'success': True, 'data': data})

    except Exception:
        logger.error(traceback.format_exc())
        return jsonify({'success': False, 'error': 'Scout failed'}), 500


@docking_bp.route('/campaign/<campaign_id>/jobs', methods=['GET'])
def get_campaign_jobs(campaign_id: str):
    """
    Get the full job list for a campaign with scout/guidance info.
    Supports ?status=completed|failed|running|queued filtering.
    """
    runner = _get_runner()
    state  = runner.get_state(campaign_id)
    if not state:
        return jsonify({'success': False, 'error': 'Campaign not found'}), 404

    status_filter = request.args.get('status')
    jobs = state.jobs
    if status_filter:
        jobs = [j for j in jobs if j.status.value == status_filter]

    return jsonify({
        'success':     True,
        'campaign_id': campaign_id,
        'n_total':     len(state.jobs),
        'n_filtered':  len(jobs),
        'jobs':        [j.to_dict() for j in jobs],
    })
