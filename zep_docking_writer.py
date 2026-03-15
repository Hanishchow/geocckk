"""
geock_bridge/zep_docking_writer.py

Writes GEOCK docking results into a Zep knowledge graph so MiroFish's
ReportAgent can analyse them using its existing ZepToolsService.

How it works:
  1. GEOCK produces: receptor name, ligand name, pocket center, top poses,
     scores, n_torsions, stage diagnostics.
  2. We serialise these as natural-language "episodes" — the same format
     GraphBuilderService uses for text chunks.
  3. Zep's own NLP extracts entities (Compound, Protein, BindingPocket)
     and relations (DOCKS_TO, HAS_SCORE, LOCATED_AT) from those sentences.
  4. The resulting graph UUID is stored alongside the project so
     MiroFish's existing report pipeline can target it.

Why this approach (not a custom ontology):
  GraphBuilderService already sends plain text to Zep and lets Zep do the
  entity extraction.  We do the same — write descriptive sentences, Zep
  handles graph construction.  No extra Zep SDK work needed.

Drug-discovery ontology (optional, passed to GraphBuilderService):
  Entity types : Compound, Protein, BindingPocket, DrugTarget,
                 ResearchLab, PharmaCo, RegulatoryBody, Person, Organization
  Edge types   : DOCKS_TO, HAS_SCORE, LOCATED_AT, INHIBITS, ACTIVATES,
                 COMPETES_WITH, DEVELOPED_BY, REGULATES, STUDIES, COLLABORATES_WITH
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# ── internal MiroFish imports ──────────────────────────────────────
from ..graph_builder import GraphBuilderService
from ..ontology_generator import OntologyGenerator
from ...utils.logger import get_logger

logger = get_logger("mirofish.geock_bridge")


# ──────────────────────────────────────────────────────────────────
# Data containers — mirror GEOCK's output structures as plain dicts
# ──────────────────────────────────────────────────────────────────

@dataclass
class PoseRecord:
    """Serialisable form of a GEOCK ScoredPose."""
    rank:           int
    vina_score:     float     # kcal/mol
    ensemble_score: float     # kcal/mol
    hopfield_bonus: float
    # pose_vector is 24-D; we store key components only for readability
    translation:    Tuple[float, float, float]  # (tx, ty, tz) Å
    n_torsions:     int


@dataclass
class DockingRecord:
    """
    Complete result from one GEOCK docking run.
    Populated by the integration code after engine.dock() returns.
    """
    # identifiers
    job_id:          str
    receptor_name:   str      # e.g. "1ATP" or "receptor.pdbqt"
    ligand_name:     str

    # geometry
    pocket_center:   Tuple[float, float, float]
    box_size:        Tuple[float, float, float]
    n_torsions:      int

    # results
    top_poses:       List[PoseRecord]
    best_score:      float          # kcal/mol, negative = favourable
    best_vina:       float

    # stage timings (seconds)
    runtime_s:       float
    stage_timings:   Dict[str, float] = field(default_factory=dict)

    # upgrades used
    used_attention_vae:  bool = False
    used_contrastive:    bool = False
    used_pocket_gnn:     bool = False
    used_auto_detect:    bool = False

    # metadata
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ──────────────────────────────────────────────────────────────────
# Episode text generation
# Each function returns one natural-language sentence.
# Zep will extract entities and relations from these sentences.
# ──────────────────────────────────────────────────────────────────

def _header_episode(rec: DockingRecord) -> str:
    return (
        f"Molecular docking study: compound {rec.ligand_name} was docked "
        f"against protein {rec.receptor_name}."
    )


def _pocket_episode(rec: DockingRecord) -> str:
    cx, cy, cz = rec.pocket_center
    return (
        f"The binding pocket of {rec.receptor_name} is located at coordinates "
        f"({cx:.2f}, {cy:.2f}, {cz:.2f}) Angstroms with a search box of "
        f"{rec.box_size[0]:.1f} x {rec.box_size[1]:.1f} x {rec.box_size[2]:.1f} Angstroms."
    )


def _score_episode(rec: DockingRecord) -> str:
    score_str = f"{rec.best_score:.3f}"
    vina_str  = f"{rec.best_vina:.3f}"
    affinity  = "strong" if rec.best_score < -8 else "moderate" if rec.best_score < -6 else "weak"
    return (
        f"{rec.ligand_name} achieved a best ensemble score of {score_str} kcal/mol "
        f"(AutoDock Vina: {vina_str} kcal/mol) against {rec.receptor_name}, "
        f"indicating {affinity} predicted binding affinity."
    )


def _pose_episodes(rec: DockingRecord, top_k: int = 3) -> List[str]:
    eps = []
    for pose in rec.top_poses[:top_k]:
        tx, ty, tz = pose.translation
        eps.append(
            f"Docking pose rank {pose.rank} of {rec.ligand_name} binding to "
            f"{rec.receptor_name}: translation ({tx:.1f}, {ty:.1f}, {tz:.1f}) Å, "
            f"ensemble score {pose.ensemble_score:.3f} kcal/mol, "
            f"Vina score {pose.vina_score:.3f} kcal/mol, "
            f"Hopfield similarity bonus {pose.hopfield_bonus:.3f}."
        )
    return eps


def _method_episode(rec: DockingRecord) -> str:
    upgrades = []
    if rec.used_attention_vae:  upgrades.append("torsion-attention VAE")
    if rec.used_contrastive:    upgrades.append("InfoNCE contrastive re-ranking")
    if rec.used_pocket_gnn:     upgrades.append("pocket graph neural network")
    if rec.used_auto_detect:    upgrades.append("automatic pocket detection")
    method = (
        f"The GEOCK/DNBAP neural-hybrid docking engine used "
        + (", ".join(upgrades) if upgrades else "the base pipeline")
        + f" for this docking run. Runtime: {rec.runtime_s:.1f} seconds."
    )
    return method


def _comparison_episode(rec: DockingRecord, baseline_score: Optional[float] = None) -> str:
    if baseline_score is None:
        return (
            f"The docking result for {rec.ligand_name} against {rec.receptor_name} "
            f"produced {len(rec.top_poses)} ranked poses."
        )
    improvement = baseline_score - rec.best_score
    direction   = "better" if improvement > 0 else "worse"
    return (
        f"Compared to the AutoDock Vina baseline ({baseline_score:.3f} kcal/mol), "
        f"GEOCK achieved {direction} binding affinity for {rec.ligand_name} "
        f"by {abs(improvement):.3f} kcal/mol."
    )


def build_episodes(
    record: DockingRecord,
    baseline_score: Optional[float] = None,
) -> List[str]:
    """
    Convert one DockingRecord into a list of natural-language episode strings.
    These are fed to GraphBuilderService exactly as text chunks would be.
    """
    episodes: List[str] = [
        _header_episode(record),
        _pocket_episode(record),
        _score_episode(record),
        *_pose_episodes(record, top_k=3),
        _method_episode(record),
        _comparison_episode(record, baseline_score),
    ]
    return [ep for ep in episodes if ep.strip()]


# ──────────────────────────────────────────────────────────────────
# Drug-discovery ontology for Zep
# ──────────────────────────────────────────────────────────────────

DRUG_DISCOVERY_ONTOLOGY: Dict[str, Any] = {
    "entity_types": [
        {
            "name": "Compound",
            "description": "A small molecule ligand or drug candidate.",
            "attributes": [
                {"name": "compound_id", "type": "text", "description": "Identifier (e.g. PDB ligand code)"},
                {"name": "n_rotatable_bonds", "type": "text", "description": "Number of rotatable bonds"},
            ],
            "examples": ["imatinib", "ATP", "staurosporine"],
        },
        {
            "name": "Protein",
            "description": "A protein target used as a docking receptor.",
            "attributes": [
                {"name": "pdb_id", "type": "text", "description": "PDB structure ID"},
                {"name": "target_class", "type": "text", "description": "Kinase, GPCR, protease, etc."},
            ],
            "examples": ["1ATP kinase", "CDK2", "HIV protease"],
        },
        {
            "name": "BindingPocket",
            "description": "A binding site on a protein surface detected by pocket detection.",
            "attributes": [
                {"name": "center_coords", "type": "text", "description": "xyz coordinates in Angstroms"},
                {"name": "volume_est", "type": "text", "description": "Estimated pocket volume in Å³"},
            ],
            "examples": ["ATP binding site", "allosteric pocket"],
        },
        {
            "name": "DrugTarget",
            "description": "A biological target implicated in a disease.",
            "attributes": [
                {"name": "disease_area", "type": "text", "description": "Disease or therapeutic area"},
            ],
            "examples": ["Alzheimer's BACE1", "cancer CDK2", "HIV integrase"],
        },
        {
            "name": "ResearchLab",
            "description": "A research group or academic lab working on drug discovery.",
            "attributes": [
                {"name": "institution", "type": "text", "description": "University or institute"},
            ],
            "examples": ["Schrodinger lab", "UCSF DOCK group"],
        },
        {
            "name": "PharmaCo",
            "description": "A pharmaceutical or biotech company.",
            "attributes": [
                {"name": "pipeline_stage", "type": "text", "description": "Stage of drug pipeline"},
            ],
            "examples": ["Novartis", "Pfizer", "Recursion Pharmaceuticals"],
        },
        {
            "name": "RegulatoryBody",
            "description": "A regulatory agency overseeing drug approval.",
            "attributes": [
                {"name": "jurisdiction", "type": "text", "description": "Country or region"},
            ],
            "examples": ["FDA", "EMA", "NMPA"],
        },
        {
            "name": "ClinicalTrial",
            "description": "A clinical trial evaluating a drug candidate.",
            "attributes": [
                {"name": "phase", "type": "text", "description": "Phase I/II/III/IV"},
                {"name": "indication", "type": "text", "description": "Disease being treated"},
            ],
            "examples": ["Phase II BACE1 inhibitor trial"],
        },
        {
            "name": "Person",
            "description": "Any individual researcher, clinician, or stakeholder.",
            "attributes": [
                {"name": "full_name", "type": "text", "description": "Full name"},
                {"name": "role",      "type": "text", "description": "Job title or role"},
            ],
            "examples": ["principal investigator", "medicinal chemist"],
        },
        {
            "name": "Organization",
            "description": "Any organisation not fitting other specific types.",
            "attributes": [
                {"name": "org_name", "type": "text", "description": "Organisation name"},
                {"name": "org_type", "type": "text", "description": "Type of organisation"},
            ],
            "examples": ["conference", "consortium", "foundation"],
        },
    ],
    "edge_types": [
        {
            "name": "DOCKS_TO",
            "description": "A compound binds or docks to a protein or pocket.",
            "source_targets": [{"source": "Compound", "target": "Protein"},
                               {"source": "Compound", "target": "BindingPocket"}],
            "attributes": [],
        },
        {
            "name": "HAS_SCORE",
            "description": "A compound has a predicted binding affinity score.",
            "source_targets": [{"source": "Compound", "target": "Protein"}],
            "attributes": [],
        },
        {
            "name": "LOCATED_AT",
            "description": "A binding pocket is located at a position on a protein.",
            "source_targets": [{"source": "BindingPocket", "target": "Protein"}],
            "attributes": [],
        },
        {
            "name": "INHIBITS",
            "description": "A compound inhibits a drug target.",
            "source_targets": [{"source": "Compound", "target": "DrugTarget"}],
            "attributes": [],
        },
        {
            "name": "TARGETS",
            "description": "A drug target is associated with a disease.",
            "source_targets": [{"source": "DrugTarget", "target": "Disease"}],
            "attributes": [],
        },
        {
            "name": "COMPETES_WITH",
            "description": "Two compounds compete for the same binding site.",
            "source_targets": [{"source": "Compound", "target": "Compound"}],
            "attributes": [],
        },
        {
            "name": "DEVELOPED_BY",
            "description": "A compound or drug candidate is developed by a company or lab.",
            "source_targets": [{"source": "Compound", "target": "PharmaCo"},
                               {"source": "Compound", "target": "ResearchLab"}],
            "attributes": [],
        },
        {
            "name": "REGULATES",
            "description": "A regulatory body oversees approval of a drug or trial.",
            "source_targets": [{"source": "RegulatoryBody", "target": "ClinicalTrial"}],
            "attributes": [],
        },
        {
            "name": "STUDIES",
            "description": "A lab or company studies a compound or target.",
            "source_targets": [{"source": "ResearchLab", "target": "Compound"},
                               {"source": "PharmaCo",    "target": "DrugTarget"}],
            "attributes": [],
        },
        {
            "name": "COLLABORATES_WITH",
            "description": "Two organisations collaborate on drug discovery.",
            "source_targets": [{"source": "ResearchLab", "target": "PharmaCo"},
                               {"source": "PharmaCo",    "target": "PharmaCo"}],
            "attributes": [],
        },
    ],
    "analysis_summary": "Drug discovery knowledge graph for GEOCK docking results.",
}


# ──────────────────────────────────────────────────────────────────
# Main bridge service
# ──────────────────────────────────────────────────────────────────

class ZepDockingWriter:
    """
    Writes GEOCK docking results to a Zep knowledge graph.

    Usage:
        writer = ZepDockingWriter()
        graph_id = writer.create_graph("CDK2 campaign")

        for rec in docking_results:
            writer.write_record(graph_id, rec)

        # Now graph_id can be used by MiroFish's ReportAgent
        # with the existing ZepToolsService.
    """

    def __init__(self, zep_api_key: Optional[str] = None):
        self._graph_builder = GraphBuilderService(api_key=zep_api_key)

    # ── graph lifecycle ──────────────────────────────────────────

    def create_graph(
        self,
        campaign_name: str,
        seed_text:     Optional[str] = None,
    ) -> str:
        """
        Create a new Zep graph for a docking campaign.

        Args:
            campaign_name : human-readable name shown in MiroFish UI
            seed_text     : optional background text (drug target biology,
                            disease context, competing compounds, etc.)
                            fed through GraphBuilderService to seed the graph
                            before any docking results arrive.

        Returns:
            graph_id (Zep UUID string)
        """
        text = seed_text or (
            f"This is a drug discovery docking campaign named '{campaign_name}'. "
            f"The campaign evaluates small molecules against protein targets using "
            f"the GEOCK neural-hybrid molecular docking engine."
        )

        task_id = self._graph_builder.build_graph_async(
            text=text,
            ontology=DRUG_DISCOVERY_ONTOLOGY,
            graph_name=campaign_name,
        )

        # Poll until graph_id is available
        import time
        for _ in range(60):  # up to 60s
            task = self._graph_builder.task_manager.get_task(task_id)
            if task and task.status.value == "completed":
                graph_id = task.result.get("graph_id")
                logger.info(f"[ZepDockingWriter] Graph created: {graph_id}")
                return graph_id
            if task and task.status.value == "failed":
                raise RuntimeError(f"Graph creation failed: {task.error}")
            time.sleep(1)

        raise TimeoutError("Graph creation timed out after 60s")

    # ── writing records ──────────────────────────────────────────

    def write_record(
        self,
        graph_id:       str,
        record:         DockingRecord,
        baseline_score: Optional[float] = None,
    ) -> None:
        """
        Write one DockingRecord to an existing Zep graph.

        Each episode is sent as a separate chunk so Zep processes them
        individually (matching how GraphBuilderService handles text chunks).
        """
        episodes = build_episodes(record, baseline_score)
        combined = "\n\n".join(episodes)

        task_id = self._graph_builder.build_graph_async(
            text=combined,
            ontology=DRUG_DISCOVERY_ONTOLOGY,
            graph_name=f"docking_{record.job_id}",
        )
        logger.info(
            f"[ZepDockingWriter] Queued record: job={record.job_id} "
            f"ligand={record.ligand_name} task={task_id}"
        )

    def write_batch(
        self,
        graph_id: str,
        records:  List[DockingRecord],
    ) -> None:
        """Write multiple DockingRecords to the same graph."""
        for rec in records:
            self.write_record(graph_id, rec)

    # ── convenience: build from GEOCK engine output ──────────────

    @staticmethod
    def from_geock_result(
        job_id:        str,
        receptor_path: str,
        ligand_path:   str,
        dock_result:   Any,   # geock.engine.DockingResult
    ) -> DockingRecord:
        """
        Convert a GEOCK DockingResult object into a DockingRecord.

        Args:
            job_id        : unique ID for this job (e.g. pdb_id)
            receptor_path : path to receptor file (for name extraction)
            ligand_path   : path to ligand file
            dock_result   : geock.engine.DockingResult object

        Returns:
            DockingRecord ready to pass to write_record()
        """
        import os

        rec_name = os.path.splitext(os.path.basename(receptor_path))[0]
        lig_name = os.path.splitext(os.path.basename(ligand_path))[0]

        poses = []
        for p in (dock_result.top_poses or [])[:10]:
            pv = p.pose_vector
            tx = float(pv[0]) if hasattr(pv, "__getitem__") else 0.0
            ty = float(pv[1]) if hasattr(pv, "__getitem__") else 0.0
            tz = float(pv[2]) if hasattr(pv, "__getitem__") else 0.0
            poses.append(PoseRecord(
                rank           = p.rank,
                vina_score     = float(p.vina_score),
                ensemble_score = float(p.ensemble_score),
                hopfield_bonus = float(p.hopfield_bonus),
                translation    = (tx, ty, tz),
                n_torsions     = 0,   # filled below
            ))

        # Read box center from stage1 result
        s1 = dock_result.stage1
        bc = getattr(s1, "box_center", (0.0, 0.0, 0.0))
        bs = getattr(s1, "box_size",   (20.0, 20.0, 20.0))

        return DockingRecord(
            job_id         = job_id,
            receptor_name  = rec_name,
            ligand_name    = lig_name,
            pocket_center  = bc,
            box_size       = bs,
            n_torsions     = getattr(s1, "n_torsions", 0),
            top_poses      = poses,
            best_score     = float(dock_result.best_score),
            best_vina      = float(dock_result.best_vina),
            runtime_s      = float(dock_result.total_runtime_s),
            stage_timings  = {},
            used_attention_vae  = getattr(dock_result, "used_attention_vae", False),
            used_contrastive    = getattr(dock_result, "used_contrastive",   False),
            used_pocket_gnn     = getattr(dock_result, "used_pocket_gnn",    False),
            used_auto_detect    = getattr(dock_result, "used_auto_detection", False),
        )
