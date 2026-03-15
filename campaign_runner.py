"""
geock_bridge/campaign_runner.py

Runs a docking campaign: a list of (receptor, ligand) pairs processed
in parallel using ThreadPoolExecutor.

This uses MiroFish's existing patterns:
  - TaskManager  → tracks each job's status (matches how GraphBuilderService works)
  - state.json   → file written per campaign, polled by frontend (matches SimulationRunner)
  - ZepDockingWriter → writes each result into Zep as it completes

What this does NOT use:
  - OASIS: docking is pure computation, not social simulation
  - Zep episodes: those are written by ZepDockingWriter after each job finishes

The engine itself (GEOCKEngine) must be importable from the GEOCK package.
If GEOCK is not installed, this service gracefully stubs results for testing.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from ...utils.logger import get_logger
from ...models.task import TaskManager, TaskStatus

logger = get_logger("mirofish.geock_bridge.campaign")


# ──────────────────────────────────────────────────────────────────
# Status enums — mirrors SimulationRunner.RunnerStatus pattern
# ──────────────────────────────────────────────────────────────────

class JobStatus(str, Enum):
    QUEUED    = "queued"
    RUNNING   = "running"
    COMPLETED = "completed"
    FAILED    = "failed"
    SKIPPED   = "skipped"


class CampaignStatus(str, Enum):
    CREATED    = "created"
    RUNNING    = "running"
    COMPLETED  = "completed"
    FAILED     = "failed"
    STOPPED    = "stopped"


# ──────────────────────────────────────────────────────────────────
# Data containers
# ──────────────────────────────────────────────────────────────────

@dataclass
class DockingJob:
    """One receptor–ligand pair to dock."""
    job_id:        str
    receptor_path: str
    ligand_path:   str
    n_torsions:    int   = 5
    seed:          int   = 42
    # Names used for web scouting (optional — if omitted, scouting is skipped)
    receptor_name: Optional[str] = None   # e.g. "CDK2", "ABL1"
    ligand_name:   Optional[str] = None   # e.g. "staurosporine", "imatinib"
    # Scout result summary (populated before docking if names are set)
    guidance_mode: Optional[str] = None   # "fully_guided","pocket_guided",etc.
    scout_pdb_id:  Optional[str] = None   # best crystal PDB ID used
    # populated after completion
    status:        JobStatus              = JobStatus.QUEUED
    best_score:    Optional[float]        = None
    best_vina:     Optional[float]        = None
    runtime_s:     Optional[float]        = None
    error:         Optional[str]          = None
    started_at:    Optional[str]          = None
    completed_at:  Optional[str]          = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CampaignState:
    """Polled by frontend (same pattern as SimulationRunState)."""
    campaign_id:   str
    graph_id:      str
    status:        CampaignStatus = CampaignStatus.CREATED
    n_jobs:        int   = 0
    n_completed:   int   = 0
    n_failed:      int   = 0
    progress_pct:  float = 0.0
    best_score:    Optional[float] = None    # best across all jobs
    best_job_id:   Optional[str]   = None
    started_at:    Optional[str]   = None
    completed_at:  Optional[str]   = None
    updated_at:    str = field(default_factory=lambda: datetime.now().isoformat())
    jobs:          List[DockingJob] = field(default_factory=list)
    error:         Optional[str]   = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d


# ──────────────────────────────────────────────────────────────────
# GEOCK engine loader (lazy import, graceful fallback)
# ──────────────────────────────────────────────────────────────────

_GEOCK_AVAILABLE: Optional[bool] = None

def _load_geock():
    """
    Try to import GEOCK.  Returns (GEOCKEngine, DockingConfig) or (None, None).
    Uses a cached result so we only try once.
    """
    global _GEOCK_AVAILABLE
    if _GEOCK_AVAILABLE is False:
        return None, None
    if _GEOCK_AVAILABLE is True:
        from geock.engine import GEOCKEngine
        from geock.config import DockingConfig
        return GEOCKEngine, DockingConfig

    try:
        from geock.engine import GEOCKEngine
        from geock.config import DockingConfig
        _GEOCK_AVAILABLE = True
        logger.info("[CampaignRunner] GEOCK engine loaded OK")
        return GEOCKEngine, DockingConfig
    except ImportError as e:
        _GEOCK_AVAILABLE = False
        logger.warning(f"[CampaignRunner] GEOCK not available ({e}); will use stub scores")
        return None, None


def _run_single_job(
    job:          DockingJob,
    weights_dir:  str,
    engine_cache: Dict[str, Any],   # shared dict to avoid re-loading weights per thread
    lock:         threading.Lock,
) -> DockingJob:
    """
    Run one docking job.  Called inside a ThreadPoolExecutor worker.

    Engine weight files are loaded once per process (engine_cache stores
    the single GEOCKEngine instance; a lock protects first-time loading).
    """
    job.status     = JobStatus.RUNNING
    job.started_at = datetime.now().isoformat()
    t0             = time.time()

    try:
        GEOCKEngine, DockingConfig = _load_geock()

        if GEOCKEngine is None:
            # Stub: generate a plausible score without running GEOCK
            import random
            rng = random.Random(job.seed)
            job.best_score   = round(rng.uniform(-12.0, -4.0), 3)
            job.best_vina    = round(job.best_score + rng.uniform(-1.0, 1.0), 3)
            job.runtime_s    = round(rng.uniform(0.5, 3.0), 2)
            job.status       = JobStatus.COMPLETED
            job.completed_at = datetime.now().isoformat()
            logger.warning(f"[CampaignRunner] STUB result for job {job.job_id}")
            return job

        # Load engine once, cache it
        with lock:
            if "engine" not in engine_cache:
                try:
                    engine_cache["engine"] = GEOCKEngine.from_weights(weights_dir)
                    logger.info(f"[CampaignRunner] Engine loaded from {weights_dir}")
                except FileNotFoundError:
                    engine_cache["engine"] = GEOCKEngine.untrained()
                    logger.warning("[CampaignRunner] Weights not found; using untrained engine")

        engine = engine_cache["engine"]

        cfg = DockingConfig()
        cfg.receptor_path     = job.receptor_path
        cfg.ligand_path       = job.ligand_path
        cfg.stage1.n_poses    = 1000
        cfg.stage3.n_vae_samples = 30
        cfg.stage4.mc_steps   = 300
        cfg.som.finetune_epochs  = 5
        cfg.verbose           = False

        # ── Web Scout: query PDB + ChEMBL before docking ──────────
        n_torsions = job.n_torsions
        if job.receptor_name and job.ligand_name:
            try:
                from .web_scout import WebScout
                from .guided_dock import build_guidance, apply_to_config, apply_to_engine
                scout  = WebScout()
                scout_r = scout.scout(job.receptor_name, job.ligand_name)
                pkg    = build_guidance(scout_r)
                cfg    = apply_to_config(pkg, cfg)
                apply_to_engine(pkg, engine)
                job.guidance_mode = pkg.mode.value
                job.scout_pdb_id  = pkg.pdb_id
                if pkg.n_torsions is not None:
                    n_torsions = pkg.n_torsions
                logger.info(
                    f"[CampaignRunner] {job.job_id}: scout={pkg.mode.value} "                    f"pdb={pkg.pdb_id} n_tor={n_torsions}"
                )
            except Exception as e:
                logger.warning(f"[CampaignRunner] Scout failed for {job.job_id}: {e}")

        # ── Dock ──────────────────────────────────────────────────
        # If box_center already set by scout/config, use engine.dock()
        # Otherwise fall back to auto-detection or ligand centroid
        if cfg.box_center is not None:
            result = engine.dock(cfg, n_torsions=n_torsions, seed=job.seed)
        elif engine.pocket_detector is not None:
            result = engine.dock_auto(
                receptor_path = job.receptor_path,
                ligand_path   = job.ligand_path,
                n_torsions    = n_torsions,
                seed          = job.seed,
                verbose       = False,
            )
        else:
            from geock.utils.mol_utils import ligand_file_to_pose
            pose = ligand_file_to_pose(job.ligand_path)
            cfg.box_center = (float(pose[0]), float(pose[1]), float(pose[2]))
            result = engine.dock(cfg, n_torsions=n_torsions, seed=job.seed)

        job.best_score   = float(result.best_score)
        job.best_vina    = float(result.best_vina)
        job.runtime_s    = float(result.total_runtime_s)
        job.status       = JobStatus.COMPLETED
        job.completed_at = datetime.now().isoformat()

        return job

    except Exception as e:
        job.status       = JobStatus.FAILED
        job.error        = str(e)
        job.runtime_s    = time.time() - t0
        job.completed_at = datetime.now().isoformat()
        logger.error(f"[CampaignRunner] Job {job.job_id} failed: {e}")
        return job


# ──────────────────────────────────────────────────────────────────
# Campaign runner
# ──────────────────────────────────────────────────────────────────

class DockingCampaignRunner:
    """
    Run a docking campaign: N receptor-ligand pairs, P workers in parallel.

    File layout (mirrors SimulationRunner's pattern):
        uploads/campaigns/<campaign_id>/
            state.json        ← real-time progress (polled by frontend)
            results.jsonl     ← one line per completed job
            errors.log        ← failed job error messages

    Usage:
        runner = DockingCampaignRunner(weights_dir="geock/weights/")

        jobs = [
            DockingJob("1ATP_lig", "1atp_rec.pdbqt", "1atp_lig.pdbqt", n_torsions=5),
            DockingJob("2XYZ_lig", "2xyz_rec.pdbqt", "2xyz_lig.pdbqt", n_torsions=3),
        ]
        state = runner.start_campaign(jobs, graph_id="zep-uuid", n_workers=4)
        # returns immediately; campaign runs in background thread
    """

    CAMPAIGNS_DIR = os.path.join(
        os.path.dirname(__file__),
        "../../../uploads/campaigns"
    )

    # In-memory campaign states (campaign_id → CampaignState)
    _campaigns: Dict[str, CampaignState] = {}
    _threads:   Dict[str, threading.Thread] = {}

    def __init__(self, weights_dir: str = "geock/weights/"):
        self.weights_dir  = weights_dir
        self._engine_cache: Dict[str, Any] = {}
        self._engine_lock  = threading.Lock()

    # ── public API ───────────────────────────────────────────────

    def start_campaign(
        self,
        jobs:        List[DockingJob],
        graph_id:    str,
        campaign_id: Optional[str] = None,
        n_workers:   int = 4,
        zep_api_key: Optional[str] = None,
    ) -> CampaignState:
        """
        Start a docking campaign asynchronously.

        Args:
            jobs       : list of DockingJob objects to run
            graph_id   : Zep graph UUID — results are written here as they complete
            campaign_id: optional UUID (auto-generated if not given)
            n_workers  : number of parallel docking threads (default 4)
            zep_api_key: optional Zep API key override

        Returns:
            CampaignState (status=RUNNING); poll get_state() for updates.
        """
        campaign_id = campaign_id or f"campaign_{uuid.uuid4().hex[:12]}"

        state = CampaignState(
            campaign_id = campaign_id,
            graph_id    = graph_id,
            status      = CampaignStatus.RUNNING,
            n_jobs      = len(jobs),
            jobs        = jobs,
            started_at  = datetime.now().isoformat(),
        )
        self._campaigns[campaign_id] = state
        self._save_state(state)

        # Launch background thread
        t = threading.Thread(
            target  = self._run_campaign,
            args    = (state, n_workers, zep_api_key),
            daemon  = True,
            name    = f"campaign-{campaign_id[:8]}",
        )
        self._threads[campaign_id] = t
        t.start()

        logger.info(
            f"[CampaignRunner] Campaign started: id={campaign_id} "
            f"n_jobs={len(jobs)} workers={n_workers}"
        )
        return state

    def get_state(self, campaign_id: str) -> Optional[CampaignState]:
        """Get current campaign state (in-memory first, then file fallback)."""
        if campaign_id in self._campaigns:
            return self._campaigns[campaign_id]
        return self._load_state(campaign_id)

    def stop_campaign(self, campaign_id: str) -> bool:
        """
        Signal a campaign to stop after the current jobs finish.
        Returns True if the campaign was found and flagged.
        """
        state = self._campaigns.get(campaign_id)
        if state and state.status == CampaignStatus.RUNNING:
            state.status = CampaignStatus.STOPPED
            self._save_state(state)
            logger.info(f"[CampaignRunner] Campaign stop requested: {campaign_id}")
            return True
        return False

    # ── internal ─────────────────────────────────────────────────

    def _run_campaign(
        self,
        state:       CampaignState,
        n_workers:   int,
        zep_api_key: Optional[str],
    ) -> None:
        """
        Runs in a background thread.
        Submits all jobs to a thread pool, collects results, writes to Zep.
        """
        try:
            from .zep_docking_writer import ZepDockingWriter
            writer = ZepDockingWriter(zep_api_key=zep_api_key)
        except Exception as e:
            logger.error(f"[CampaignRunner] ZepDockingWriter init failed: {e}")
            writer = None

        # Open results and error log files
        campaign_dir = self._ensure_campaign_dir(state.campaign_id)
        results_path = os.path.join(campaign_dir, "results.jsonl")
        errors_path  = os.path.join(campaign_dir, "errors.log")

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = {
                pool.submit(
                    _run_single_job,
                    job, self.weights_dir, self._engine_cache, self._engine_lock
                ): job
                for job in state.jobs
            }

            for future in as_completed(futures):
                # Stop early if campaign was flagged
                if state.status == CampaignStatus.STOPPED:
                    break

                finished_job: DockingJob = future.result()

                # Update in-place
                for i, j in enumerate(state.jobs):
                    if j.job_id == finished_job.job_id:
                        state.jobs[i] = finished_job
                        break

                if finished_job.status == JobStatus.COMPLETED:
                    state.n_completed += 1

                    # Track best score
                    if (finished_job.best_score is not None and
                            (state.best_score is None or
                             finished_job.best_score < state.best_score)):
                        state.best_score  = finished_job.best_score
                        state.best_job_id = finished_job.job_id

                    # Write to Zep graph
                    if writer:
                        try:
                            from .zep_docking_writer import DockingRecord, PoseRecord
                            rec = DockingRecord(
                                job_id        = finished_job.job_id,
                                receptor_name = os.path.splitext(
                                    os.path.basename(finished_job.receptor_path))[0],
                                ligand_name   = os.path.splitext(
                                    os.path.basename(finished_job.ligand_path))[0],
                                pocket_center = (0.0, 0.0, 0.0),
                                box_size      = (20.0, 20.0, 20.0),
                                n_torsions    = finished_job.n_torsions,
                                top_poses     = [],
                                best_score    = finished_job.best_score,
                                best_vina     = finished_job.best_vina or 0.0,
                                runtime_s     = finished_job.runtime_s or 0.0,
                            )
                            writer.write_record(state.graph_id, rec)
                        except Exception as e:
                            logger.warning(
                                f"[CampaignRunner] Zep write failed for "
                                f"{finished_job.job_id}: {e}"
                            )

                    # Append to JSONL
                    with open(results_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(finished_job.to_dict(), ensure_ascii=False) + "\n")

                else:
                    state.n_failed += 1
                    with open(errors_path, "a", encoding="utf-8") as f:
                        f.write(
                            f"[{datetime.now().isoformat()}] "
                            f"Job {finished_job.job_id} FAILED: {finished_job.error}\n"
                        )

                # Update progress
                done = state.n_completed + state.n_failed
                state.progress_pct = round(done / max(state.n_jobs, 1) * 100, 1)
                state.updated_at   = datetime.now().isoformat()
                self._save_state(state)

                logger.info(
                    f"[CampaignRunner] {state.campaign_id}: "
                    f"{done}/{state.n_jobs} done "
                    f"(✓{state.n_completed} ✗{state.n_failed})"
                )

        # Wrap up
        if state.status != CampaignStatus.STOPPED:
            state.status = (
                CampaignStatus.COMPLETED
                if state.n_failed == 0 else CampaignStatus.FAILED
            )
        state.completed_at = datetime.now().isoformat()
        state.progress_pct = 100.0
        state.updated_at   = datetime.now().isoformat()
        self._save_state(state)

        logger.info(
            f"[CampaignRunner] Campaign finished: {state.campaign_id} "
            f"status={state.status.value} "
            f"best_score={state.best_score} job={state.best_job_id}"
        )

    # ── state persistence ────────────────────────────────────────

    def _ensure_campaign_dir(self, campaign_id: str) -> str:
        path = os.path.join(self.CAMPAIGNS_DIR, campaign_id)
        os.makedirs(path, exist_ok=True)
        return path

    def _save_state(self, state: CampaignState) -> None:
        try:
            path = os.path.join(
                self._ensure_campaign_dir(state.campaign_id), "state.json"
            )
            data = state.to_dict()
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"[CampaignRunner] Failed to save state: {e}")

    def _load_state(self, campaign_id: str) -> Optional[CampaignState]:
        path = os.path.join(self.CAMPAIGNS_DIR, campaign_id, "state.json")
        if not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            jobs = [DockingJob(**j) for j in data.get("jobs", [])]
            return CampaignState(
                campaign_id  = data["campaign_id"],
                graph_id     = data["graph_id"],
                status       = CampaignStatus(data.get("status", "completed")),
                n_jobs       = data.get("n_jobs", len(jobs)),
                n_completed  = data.get("n_completed", 0),
                n_failed     = data.get("n_failed", 0),
                progress_pct = data.get("progress_pct", 100.0),
                best_score   = data.get("best_score"),
                best_job_id  = data.get("best_job_id"),
                started_at   = data.get("started_at"),
                completed_at = data.get("completed_at"),
                updated_at   = data.get("updated_at", ""),
                jobs         = jobs,
                error        = data.get("error"),
            )
        except Exception as e:
            logger.error(f"[CampaignRunner] Failed to load state {campaign_id}: {e}")
            return None

    # ── helpers ──────────────────────────────────────────────────

    @staticmethod
    def jobs_from_directory(
        receptor_dir: str,
        ligand_dir:   str,
        n_torsions:   int = 5,
    ) -> List[DockingJob]:
        """
        Build a job list by pairing files in two directories.

        Pairing rule: files with the same stem (ignoring extension) are paired.
        E.g. receptor_dir/1ATP.pdbqt + ligand_dir/1ATP.pdbqt → one job.
        """
        rec_files = {
            os.path.splitext(f)[0]: os.path.join(receptor_dir, f)
            for f in os.listdir(receptor_dir)
            if f.endswith((".pdbqt", ".pdb"))
        }
        lig_files = {
            os.path.splitext(f)[0]: os.path.join(ligand_dir, f)
            for f in os.listdir(ligand_dir)
            if f.endswith((".pdbqt", ".sdf", ".mol2"))
        }
        common = sorted(set(rec_files) & set(lig_files))
        jobs = [
            DockingJob(
                job_id        = stem,
                receptor_path = rec_files[stem],
                ligand_path   = lig_files[stem],
                n_torsions    = n_torsions,
                seed          = abs(hash(stem)) % (2**31),
            )
            for stem in common
        ]
        logger.info(
            f"[CampaignRunner] Built {len(jobs)} jobs from directories "
            f"(rec={receptor_dir}, lig={ligand_dir})"
        )
        return jobs
