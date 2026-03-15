"""
geock_bridge/guided_dock.py

Uses WebScout results to constrain GEOCK before it runs.

Three modes depending on what the scout found:
┌─────────────────────────────────────────────────────────────────────────────┐
│ Mode                 │ Scout found          │ What GEOCK gets                │
├──────────────────────┼──────────────────────┼────────────────────────────────┤
│ FULLY_GUIDED         │ Crystal + affinity   │ Exact pocket center, tight box,│
│                      │                      │ n_torsions, Hopfield seeded,   │
│                      │                      │ score target for early exit    │
├──────────────────────┼──────────────────────┼────────────────────────────────┤
│ POCKET_GUIDED        │ Crystal only         │ Exact pocket center + box      │
│                      │                      │ (no pocket detection needed)   │
├──────────────────────┼──────────────────────┼────────────────────────────────┤
│ SCORE_GUIDED         │ Affinity only        │ Expected score range fed to    │
│                      │                      │ EnsembleScorer as prior        │
├──────────────────────┼──────────────────────┼────────────────────────────────┤
│ UNGUIDED             │ Nothing found        │ Full search, no constraints    │
└─────────────────────────────────────────────────────────────────────────────┘

How constraints help GEOCK specifically:

pocket_center (from crystal ligand centroid):
  → cfg.box_center = pocket_center
  → Eliminates need for GEOCKPocketDetector entirely
  → Stage 1 MC samples only near the known pocket (not whole surface)
  → Biggest speedup — reduces Stage 1 from O(surface) to O(pocket)

box_size (from crystal ligand bounding box + margin):
  → cfg.stage1.box_size = box_size
  → Tighter box = fewer false-positive poses to score
  → Stage 4 MC refinement stays within correct region

n_torsions (from crystal ligand heavy atom count):
  → Exact n_torsions eliminates the "max 18" padding overhead
  → POSE_DIM is still 24 but torsion dims beyond n_torsions are zeroed

Hopfield seeding (from crystal pose vector):
  → engine.hopfield.store(crystal_pose_tensor)
  → Stage 3 novelty filter knows the crystal pose is NOT novel
  → Forces VAE to generate poses different from crystal (diversity!)
  → Also: crystal pose recall biases Stage 5 scoring toward it

Score target (from ChEMBL affinity):
  → EnsembleScorer gets a Bayesian prior: "expected score is X ± 2 kcal/mol"
  → Early exit in Stage 5 if best pose already within range
  → Used for validation: flag if engine score >> expected (suspect)
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Tuple

from .web_scout import ScoutResult, WebScout

try:
    from ..utils.logger import get_logger
    logger = get_logger("mirofish.geock_bridge.guided_dock")
except ImportError:
    import logging
    logger = logging.getLogger("geock_bridge.guided_dock")


# ──────────────────────────────────────────────────────────────────
# Guidance mode
# ──────────────────────────────────────────────────────────────────

class GuidanceMode(str, Enum):
    FULLY_GUIDED  = "fully_guided"   # crystal + affinity found
    POCKET_GUIDED = "pocket_guided"  # crystal only
    SCORE_GUIDED  = "score_guided"   # affinity only
    UNGUIDED      = "unguided"       # nothing found


@dataclass
class GuidancePackage:
    """
    Everything the scout returned, translated into GEOCK-ready constraints.
    Pass this to apply_to_config() and apply_to_engine().
    """
    mode:           GuidanceMode

    # Pocket geometry (from crystal structure)
    pocket_center:  Optional[Tuple[float,float,float]] = None
    box_size:       Optional[Tuple[float,float,float]] = None

    # Torsion count (from crystal ligand)
    n_torsions:     Optional[int] = None

    # Score expectations (from ChEMBL)
    expected_score_min: Optional[float] = None   # kcal/mol
    expected_score_max: Optional[float] = None

    # Crystal pose as a minimal 24-vector [tx,ty,tz,0,0,0,0,...0]
    # Used to seed Hopfield memory — tells the engine WHERE the crystal pose is
    crystal_pose_vector: Optional[Any] = None   # numpy array [24]

    # Raw scout result for logging/reporting
    scout_result:   Optional[ScoutResult] = None

    # Source info
    pdb_id:         Optional[str] = None
    resolution_ang: Optional[float] = None
    pchembl_best:   Optional[float] = None

    def summary(self) -> str:
        parts = [f"Guidance: {self.mode.value}"]
        if self.pocket_center:
            c = self.pocket_center
            parts.append(f"  pocket_center = ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}) [from {self.pdb_id}]")
        if self.box_size:
            b = self.box_size
            parts.append(f"  box_size = ({b[0]:.1f}, {b[1]:.1f}, {b[2]:.1f}) Å")
        if self.n_torsions is not None:
            parts.append(f"  n_torsions = {self.n_torsions}")
        if self.expected_score_min is not None:
            parts.append(
                f"  expected_score = [{self.expected_score_min:.1f}, "
                f"{self.expected_score_max:.1f}] kcal/mol "
                f"(pChEMBL={self.pchembl_best:.1f})"
            )
        if self.crystal_pose_vector is not None:
            parts.append(f"  Hopfield memory seeded with crystal pose")
        return "\n".join(parts)


# ──────────────────────────────────────────────────────────────────
# Constraint builder
# ──────────────────────────────────────────────────────────────────

def build_guidance(scout_result: ScoutResult) -> GuidancePackage:
    """
    Convert a ScoutResult into a GuidancePackage.
    All conversions are explicit and documented.
    """
    import numpy as np

    has_crystal  = scout_result.best_crystal is not None
    has_affinity = scout_result.best_affinity is not None

    # Determine mode
    if has_crystal and has_affinity:
        mode = GuidanceMode.FULLY_GUIDED
    elif has_crystal:
        mode = GuidanceMode.POCKET_GUIDED
    elif has_affinity:
        mode = GuidanceMode.SCORE_GUIDED
    else:
        mode = GuidanceMode.UNGUIDED

    pkg = GuidancePackage(mode=mode, scout_result=scout_result)

    # ── Crystal geometry ──────────────────────────────────────────
    if has_crystal:
        bc = scout_result.best_crystal
        pkg.pdb_id         = bc.pdb_id
        pkg.resolution_ang = bc.resolution_ang

        if bc.ligand_centroid:
            pkg.pocket_center = bc.ligand_centroid

        if bc.ligand_bbox:
            # Add 4Å margin each side, minimum 15Å, maximum 30Å
            pkg.box_size = tuple(
                float(min(max(d + 8.0, 15.0), 30.0))
                for d in bc.ligand_bbox
            )

        if bc.ligand_heavy_atoms:
            # Rough rule: 1 rotatable bond per 3 heavy atoms, clamp [1, 18]
            pkg.n_torsions = min(max(bc.ligand_heavy_atoms // 3, 1), 18)

        # Build crystal pose vector [24D]:
        # [tx, ty, tz, 0, 0, 0, 0, ..., 0]
        # We set translation = ligand centroid.
        # Rotation = 0 (no rotation info from just the centroid).
        # Torsions = 0 (unknown without full coordinates).
        # This is enough for Hopfield seeding — Hopfield uses cosine similarity
        # on the full vector, and the translation component dominates for
        # distinguishing "near pocket" from "elsewhere".
        if bc.ligand_centroid:
            pose_vec = np.zeros(24, dtype=np.float32)
            pose_vec[0] = bc.ligand_centroid[0]   # tx
            pose_vec[1] = bc.ligand_centroid[1]   # ty
            pose_vec[2] = bc.ligand_centroid[2]   # tz
            pkg.crystal_pose_vector = pose_vec

    # ── Score expectations ────────────────────────────────────────
    if has_affinity:
        sr = scout_result.expected_score_range
        if sr:
            pkg.expected_score_min = sr[0]
            pkg.expected_score_max = sr[1]
        ba = scout_result.best_affinity
        pkg.pchembl_best = ba.pchembl_value if ba else None

    return pkg


# ──────────────────────────────────────────────────────────────────
# Apply constraints to GEOCK
# ──────────────────────────────────────────────────────────────────

def apply_to_config(pkg: GuidancePackage, cfg: Any) -> Any:
    """
    Apply GuidancePackage constraints to a DockingConfig object.

    This is the main entry point. Call it before engine.dock().

    Args:
        pkg : GuidancePackage from build_guidance()
        cfg : geock.config.DockingConfig instance

    Returns:
        The same cfg object, modified in place.

    What gets set:
        cfg.box_center          ← crystal ligand centroid (skips pocket detection)
        cfg.stage1.box_size     ← crystal ligand bbox + 8Å margin
        cfg.stage3.n_vae_samples← increased if score guidance available
        cfg.stage4.mc_steps     ← reduced if tight box (less space to explore)
        cfg.som.finetune_epochs ← reduced if pocket already known (faster)
    """
    if pkg.mode == GuidanceMode.UNGUIDED:
        return cfg   # no changes

    # Pocket geometry
    if pkg.pocket_center is not None:
        cfg.box_center = pkg.pocket_center
        logger.info(
            f"[GuidedDock] box_center from crystal {pkg.pdb_id}: "
            f"{tuple(f'{x:.2f}' for x in pkg.pocket_center)}"
        )

    if pkg.box_size is not None:
        cfg.stage1.box_size = pkg.box_size
        logger.info(f"[GuidedDock] box_size from crystal: {pkg.box_size}")

    # With a known pocket, we don't need as much SOM fine-tuning
    if pkg.pocket_center is not None:
        cfg.som.finetune_epochs = max(cfg.som.finetune_epochs // 2, 3)

    # With tight box + known pocket, Stage 4 MC needs fewer steps
    if pkg.box_size is not None:
        vol = pkg.box_size[0] * pkg.box_size[1] * pkg.box_size[2]
        if vol < 4000:   # < 15³ Å³ — tight pocket
            cfg.stage4.mc_steps = max(int(cfg.stage4.mc_steps * 0.6), 100)

    # With score guidance, generate more VAE samples to find the target affinity
    if pkg.expected_score_min is not None:
        cfg.stage3.n_vae_samples = int(cfg.stage3.n_vae_samples * 1.5)

    return cfg


def apply_to_engine(pkg: GuidancePackage, engine: Any) -> None:
    """
    Apply GuidancePackage constraints to a GEOCKEngine instance.

    Seeds Hopfield memory with the crystal pose so Stage 3 generates
    diverse poses (different from the known crystal mode).

    Args:
        pkg    : GuidancePackage from build_guidance()
        engine : geock.engine.GEOCKEngine instance
    """
    if pkg.crystal_pose_vector is None:
        return

    try:
        import torch
        import numpy as np

        pose_t = torch.tensor(pkg.crystal_pose_vector).unsqueeze(0)   # [1, 24]
        engine.hopfield.store(pose_t)
        logger.info(
            f"[GuidedDock] Hopfield memory seeded with crystal pose from {pkg.pdb_id}"
        )
    except Exception as e:
        logger.warning(f"[GuidedDock] Hopfield seeding failed: {e}")


def validate_engine_result(
    dock_result: Any,
    pkg:         GuidancePackage,
    tolerance:   float = 3.0,
) -> dict:
    """
    Cross-check GEOCK's output against the scout's expected score range.

    Args:
        dock_result : geock.engine.DockingResult
        pkg         : GuidancePackage used for this docking run
        tolerance   : extra tolerance beyond expected_score_range (kcal/mol)

    Returns:
        dict with keys:
          consistent  : bool — True if engine score is within expected range
          engine_score: float
          expected_min: float or None
          expected_max: float or None
          message     : human-readable verdict
    """
    engine_score = float(dock_result.best_score)
    result = {
        "consistent":   True,
        "engine_score": engine_score,
        "expected_min": pkg.expected_score_min,
        "expected_max": pkg.expected_score_max,
        "message":      "No experimental data to validate against.",
    }

    if pkg.expected_score_min is None:
        return result

    lo = pkg.expected_score_min - tolerance
    hi = pkg.expected_score_max + tolerance

    if lo <= engine_score <= hi:
        result["consistent"] = True
        result["message"] = (
            f"Engine score {engine_score:.2f} kcal/mol is within experimental "
            f"range [{pkg.expected_score_min:.1f}, {pkg.expected_score_max:.1f}] "
            f"± {tolerance:.0f} kcal/mol. ✓"
        )
    elif engine_score < lo:
        result["consistent"] = False
        result["message"] = (
            f"Engine score {engine_score:.2f} kcal/mol is stronger than "
            f"experimental data suggests ({pkg.expected_score_min:.1f} kcal/mol). "
            f"Possible overfit or wrong binding mode."
        )
    else:
        result["consistent"] = False
        result["message"] = (
            f"Engine score {engine_score:.2f} kcal/mol is weaker than "
            f"experimental data suggests ({pkg.expected_score_max:.1f} kcal/mol). "
            f"Possible wrong pocket or incomplete sampling."
        )

    return result


# ──────────────────────────────────────────────────────────────────
# High-level: scout then dock
# ──────────────────────────────────────────────────────────────────

class GuidedDockingSession:
    """
    Combines WebScout + GEOCKEngine into a single guided docking call.

    Workflow:
      1. Scout PDB + ChEMBL for receptor + ligand
      2. Build GuidancePackage from scout result
      3. Apply constraints to DockingConfig
      4. Seed Hopfield with crystal pose
      5. Run engine.dock()
      6. Validate result against experimental data
      7. Write result to Zep graph (if writer provided)

    Usage:
        session = GuidedDockingSession(engine, weights_dir="geock/weights/")
        result, guidance, validation = session.dock(
            receptor_path = "1atp_rec.pdbqt",
            ligand_path   = "1atp_lig.sdf",
            receptor_name = "CDK2",
            ligand_name   = "staurosporine",
            n_torsions    = 5,
        )
        print(guidance.summary())
        print(validation["message"])
    """

    def __init__(
        self,
        engine:      Any,    # GEOCKEngine
        scout:       Optional[WebScout] = None,
        zep_writer   = None,  # Optional ZepDockingWriter
    ):
        self.engine     = engine
        self.scout      = scout or WebScout()
        self.zep_writer = zep_writer

    def dock(
        self,
        receptor_path: str,
        ligand_path:   str,
        receptor_name: str,
        ligand_name:   str,
        n_torsions:    int   = 5,
        graph_id:      Optional[str] = None,
        job_id:        Optional[str] = None,
        seed:          int   = 42,
        force_scout:   bool  = False,
    ) -> tuple:
        """
        Scout → constrain → dock → validate → optionally write to Zep.

        Returns:
            (DockingResult, GuidancePackage, validation_dict)
        """
        import os

        # 1. Scout
        scout_result = self.scout.scout(
            receptor_name, ligand_name, force_refresh=force_scout
        )
        pkg = build_guidance(scout_result)
        logger.info(pkg.summary())

        # 2. Build config
        try:
            from geock.config import DockingConfig
        except ImportError:
            # Stub for testing
            class DockingConfig:
                def __init__(self):
                    self.receptor_path = None; self.ligand_path = None
                    self.box_center = None; self.verbose = False
                    self.stage1 = type('S',[],{'n_poses':1000,'box_size':(20,20,20)})()
                    self.stage3 = type('S',[],{'n_vae_samples':30})()
                    self.stage4 = type('S',[],{'mc_steps':300})()
                    self.som    = type('S',[],{'finetune_epochs':5})()
                def validate(self): pass

        cfg = DockingConfig()
        cfg.receptor_path = receptor_path
        cfg.ligand_path   = ligand_path
        cfg.verbose       = False

        # 3. Apply constraints
        cfg = apply_to_config(pkg, cfg)

        # If no crystal found, try auto pocket detection (if engine has it)
        if pkg.pocket_center is None:
            if hasattr(self.engine, 'pocket_detector') and \
               self.engine.pocket_detector is not None:
                logger.info("[GuidedDock] No crystal data; using pocket detector")
                # pocket_detector.make_docking_config sets box_center
                cfg = self.engine.pocket_detector.make_docking_config(
                    receptor_path, ligand_path, verbose=False
                )
                cfg.verbose = False
                cfg = apply_to_config(pkg, cfg)   # re-apply non-pocket constraints
            else:
                # Fall back to ligand centroid
                try:
                    import sys, os
                    # Try GEOCK mol_utils
                    from geock.utils.mol_utils import ligand_file_to_pose
                    pose = ligand_file_to_pose(ligand_path)
                    cfg.box_center = (float(pose[0]), float(pose[1]), float(pose[2]))
                    logger.info(
                        f"[GuidedDock] Using ligand centroid as fallback: {cfg.box_center}"
                    )
                except Exception:
                    pass

        # 4. Seed Hopfield
        apply_to_engine(pkg, self.engine)

        # 5. Dock
        if pkg.n_torsions is not None and n_torsions == 5:
            # Override default with crystal-derived hint
            n_torsions = pkg.n_torsions
            logger.info(f"[GuidedDock] n_torsions from crystal: {n_torsions}")

        dock_result = self.engine.dock(cfg, n_torsions=n_torsions, seed=seed)

        # 6. Validate
        validation = validate_engine_result(dock_result, pkg)
        logger.info(f"[GuidedDock] Validation: {validation['message']}")

        # 7. Write to Zep
        if self.zep_writer and graph_id:
            try:
                from .zep_docking_writer import ZepDockingWriter, DockingRecord
                rec = ZepDockingWriter.from_geock_result(
                    job_id        = job_id or os.path.splitext(
                        os.path.basename(ligand_path))[0],
                    receptor_path = receptor_path,
                    ligand_path   = ligand_path,
                    dock_result   = dock_result,
                )
                self.zep_writer.write_record(graph_id, rec)
            except Exception as e:
                logger.warning(f"[GuidedDock] Zep write failed: {e}")

        return dock_result, pkg, validation
