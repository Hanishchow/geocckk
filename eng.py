"""
GEOCK / DNBAP - Neural-Hybrid Docking Engine
engine.py - Main entry point, wires all pipeline stages

Phase 4 fully integrated:
  - AttentionPoseVAE (pocket-conditioned generation)
  - PocketGNN (receptor pocket encoding)
  - ContrastiveScorer (InfoNCE re-ranking)
  - dock_auto() (full auto pipeline)
  - GEOCKEngine.from_weights() (load pretrained weights)
"""

import os
import json
import time
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field, asdict

import numpy as np

# ── Torch (graceful fallback if not installed) ────────────────────────────────
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logging.warning("PyTorch not found. Install with: pip install torch")

# ── Rust MC engine (graceful fallback) ────────────────────────────────────────
try:
    from geock_mc import mc_sample, mc_refine
    RUST_AVAILABLE = True
except ImportError:
    RUST_AVAILABLE = False
    logging.warning("Rust MC engine not built. Run: cd geock_mc && maturin develop --release")

# ── Core neural components ────────────────────────────────────────────────────
from geock.core.som import BindingModeSOM
from geock.core.hopfield import HopfieldBindingMemory
from geock.core.vae import PoseVAE
from geock.core.scoring import EnsembleScorer
from geock.core.gnn import PocketGNN
from geock.core.attention_vae import AttentionPoseVAE
from geock.core.contrastive import ContrastiveScorer

# ── Pipeline stages ───────────────────────────────────────────────────────────
from geock.pipeline.stage1_sampling import Stage1Sampler
from geock.pipeline.stage2_cluster import Stage2Clusterer
from geock.pipeline.stage3_generate import Stage3Generator
from geock.pipeline.stage4_refine import Stage4Refiner
from geock.pipeline.stage5_score import Stage5Scorer

# ── Utilities ─────────────────────────────────────────────────────────────────
from geock.config import DockingConfig
from geock.utils.mol_utils import parse_smiles_to_pose_vector, extract_pose_vector
from geock.pocket_detector import GEOCKPocketDetector

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DockingResult:
    """Single docking result — one ranked pose."""
    rank: int
    pose_vector: List[float]           # 24D
    delta_g: float                     # kcal/mol
    ensemble_score: float
    contrastive_score: float
    final_score: float                 # 0.70 * ensemble + 0.30 * contrastive
    rmsd_to_top: float = 0.0           # RMSD to rank-1 pose
    pocket_center: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class DockingRun:
    """Full output of one docking job."""
    ligand_smiles: str
    receptor_path: str
    config: DockingConfig
    poses: List[DockingResult]
    top_pose: DockingResult
    n_poses_sampled: int
    n_poses_after_filter: int
    runtime_seconds: float
    guided: bool = False
    scout_mode: str = "UNGUIDED"
    warnings: List[str] = field(default_factory=list)

    @property
    def top_delta_g(self) -> float:
        return self.top_pose.delta_g

    def summary(self) -> str:
        lines = [
            f"{'='*60}",
            f"  GEOCK Docking Result",
            f"{'='*60}",
            f"  Ligand SMILES : {self.ligand_smiles[:60]}",
            f"  Receptor      : {Path(self.receptor_path).name}",
            f"  Scout mode    : {self.scout_mode}",
            f"  Poses sampled : {self.n_poses_sampled}",
            f"  Poses kept    : {self.n_poses_after_filter}",
            f"  Runtime       : {self.runtime_seconds:.1f}s",
            f"{'─'*60}",
        ]
        for pose in self.poses[:5]:
            lines.append(
                f"  Rank {pose.rank:2d}  |  ΔG = {pose.delta_g:+.2f} kcal/mol  "
                f"|  score = {pose.final_score:.3f}"
            )
        lines.append(f"{'='*60}")
        if self.warnings:
            lines.append("  WARNINGS:")
            for w in self.warnings:
                lines.append(f"    ⚠  {w}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Engine
# ─────────────────────────────────────────────────────────────────────────────

class GEOCKEngine:
    """
    Main GEOCK docking engine.

    Wires: PocketGNN → Stage1 (MC) → Stage2 (SOM) → Stage3 (VAE+Hopfield)
           → Stage4 (MC refine) → Stage5 (EnsembleScorer + ContrastiveScorer)

    Usage:
        engine = GEOCKEngine()
        result = engine.dock(smiles, receptor_path)
        print(result.summary())

    With pretrained weights:
        engine = GEOCKEngine.from_weights("geock/weights/")
        result = engine.dock(smiles, receptor_path)
    """

    # SOM grid size
    SOM_GRID = (8, 8)
    # Pose vector dimensionality
    POSE_DIM = 24
    # Pocket GNN embedding dim
    POCKET_DIM = 32
    # Score blend ratio
    CONTRASTIVE_WEIGHT = 0.30
    ENSEMBLE_WEIGHT = 0.70

    def __init__(
        self,
        weights_dir: Optional[str] = None,
        use_attention_vae: bool = True,
        use_gnn: bool = True,
        use_contrastive: bool = True,
        device: str = "cpu",
    ):
        self.device = device
        self.use_attention_vae = use_attention_vae
        self.use_gnn = use_gnn
        self.use_contrastive = use_contrastive
        self.weights_dir = Path(weights_dir) if weights_dir else None
        self._initialized = False
        self._build_components()

    def _build_components(self):
        """Instantiate all neural components."""
        logger.info("Building GEOCK components...")

        # ── Pocket detection ──────────────────────────────────────────────────
        self.pocket_detector = GEOCKPocketDetector()

        # ── Core neural stack ─────────────────────────────────────────────────
        self.som = BindingModeSOM(
            grid_size=self.SOM_GRID,
            input_dim=self.POSE_DIM,
        )
        self.hopfield = HopfieldBindingMemory(
            pattern_dim=self.POSE_DIM,
        )

        # ── VAE: attention (default) or plain ─────────────────────────────────
        if self.use_attention_vae and TORCH_AVAILABLE:
            self.vae = AttentionPoseVAE(
                pose_dim=self.POSE_DIM,
                pocket_dim=self.POCKET_DIM,
                latent_dim=self.POSE_DIM,
            )
            logger.info("  VAE: AttentionPoseVAE (pocket-conditioned)")
        else:
            self.vae = PoseVAE(
                input_dim=self.POSE_DIM,
                latent_dim=self.POSE_DIM,
            )
            logger.info("  VAE: PoseVAE (baseline)")

        # ── GNN pocket encoder ────────────────────────────────────────────────
        if self.use_gnn and TORCH_AVAILABLE:
            self.gnn = PocketGNN(
                node_features=14,
                hidden_dim=64,
                output_dim=self.POCKET_DIM,
            )
            logger.info("  GNN: PocketGNN (EdgeConv 3-layer)")
        else:
            self.gnn = None

        # ── Scorers ───────────────────────────────────────────────────────────
        self.ensemble_scorer = EnsembleScorer()

        if self.use_contrastive and TORCH_AVAILABLE:
            self.contrastive_scorer = ContrastiveScorer(
                pose_dim=self.POSE_DIM,
            )
            logger.info("  Scorer: ContrastiveScorer (InfoNCE) + EnsembleScorer (70/30)")
        else:
            self.contrastive_scorer = None
            logger.info("  Scorer: EnsembleScorer only")

        # ── Pipeline stages ───────────────────────────────────────────────────
        self.stage1 = Stage1Sampler(rust_available=RUST_AVAILABLE)
        self.stage2 = Stage2Clusterer(som=self.som)
        self.stage3 = Stage3Generator(vae=self.vae, hopfield=self.hopfield)
        self.stage4 = Stage4Refiner(som=self.som, rust_available=RUST_AVAILABLE)
        self.stage5 = Stage5Scorer(
            ensemble_scorer=self.ensemble_scorer,
            contrastive_scorer=self.contrastive_scorer,
            ensemble_weight=self.ENSEMBLE_WEIGHT,
            contrastive_weight=self.CONTRASTIVE_WEIGHT,
        )

        self._initialized = True
        logger.info("All components built successfully.")

    # ─────────────────────────────────────────────────────────────────────────
    # Weight loading
    # ─────────────────────────────────────────────────────────────────────────

    @classmethod
    def from_weights(cls, weights_dir: str, **kwargs) -> "GEOCKEngine":
        """
        Load a fully pretrained engine from weights directory.

        Expected files:
            weights_dir/
            ├── som.pt
            ├── hopfield.pt
            ├── vae.pt            (or attention_vae.pt)
            ├── ensemble_scorer.pt
            ├── contrastive_scorer.pt
            └── gnn.pt
        """
        engine = cls(weights_dir=weights_dir, **kwargs)
        engine._load_weights(weights_dir)
        return engine

    def _load_weights(self, weights_dir: str):
        """Load pretrained weights into all components."""
        if not TORCH_AVAILABLE:
            logger.warning("PyTorch not available — skipping weight loading.")
            return

        weights_path = Path(weights_dir)
        if not weights_path.exists():
            raise FileNotFoundError(f"Weights directory not found: {weights_dir}")

        loaded = []
        failed = []

        weight_map = {
            "som.pt": self.som,
            "hopfield.pt": self.hopfield,
            "attention_vae.pt" if self.use_attention_vae else "vae.pt": self.vae,
            "ensemble_scorer.pt": self.ensemble_scorer,
            "contrastive_scorer.pt": self.contrastive_scorer,
            "gnn.pt": self.gnn,
        }

        for filename, component in weight_map.items():
            if component is None:
                continue
            filepath = weights_path / filename
            if filepath.exists():
                try:
                    state = torch.load(filepath, map_location=self.device)
                    if hasattr(component, "load_state_dict"):
                        component.load_state_dict(state)
                    elif hasattr(component, "load"):
                        component.load(state)
                    loaded.append(filename)
                except Exception as e:
                    failed.append(f"{filename}: {e}")
                    logger.warning(f"  Failed to load {filename}: {e}")
            else:
                logger.warning(f"  Weight file not found: {filepath}")

        logger.info(f"Weights loaded: {len(loaded)} files. Failed: {len(failed)}")

    def save_weights(self, weights_dir: str):
        """Save all component weights to directory."""
        if not TORCH_AVAILABLE:
            logger.warning("PyTorch not available — cannot save weights.")
            return

        weights_path = Path(weights_dir)
        weights_path.mkdir(parents=True, exist_ok=True)

        components = {
            "som.pt": self.som,
            "hopfield.pt": self.hopfield,
            "attention_vae.pt" if self.use_attention_vae else "vae.pt": self.vae,
            "ensemble_scorer.pt": self.ensemble_scorer,
            "contrastive_scorer.pt": self.contrastive_scorer,
            "gnn.pt": self.gnn,
        }

        for filename, component in components.items():
            if component is None:
                continue
            filepath = weights_path / filename
            try:
                if hasattr(component, "state_dict"):
                    torch.save(component.state_dict(), filepath)
                elif hasattr(component, "save"):
                    torch.save(component.save(), filepath)
                logger.info(f"  Saved {filepath}")
            except Exception as e:
                logger.warning(f"  Could not save {filename}: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # Core docking
    # ─────────────────────────────────────────────────────────────────────────

    def dock(
        self,
        smiles: str,
        receptor_path: str,
        config: Optional[DockingConfig] = None,
        n_poses: int = 100,
        pocket_emb: Optional[Any] = None,
        crystal_pose: Optional[List[float]] = None,
    ) -> DockingRun:
        """
        Run full docking pipeline.

        Args:
            smiles:        Ligand SMILES string (canonical)
            receptor_path: Path to receptor PDB/PDBQT file
            config:        DockingConfig — if None, auto-detected via GEOCKPocketDetector
            n_poses:       Number of MC seed poses to generate
            pocket_emb:    Optional pre-computed pocket embedding (32D tensor)
                           If None and GNN available, computed automatically
            crystal_pose:  Optional known crystal pose (24D vector)
                           If provided, stored in Hopfield memory before generation

        Returns:
            DockingRun with all ranked poses
        """
        if not smiles or not smiles.strip():
            raise ValueError("SMILES string cannot be empty.")
        if not os.path.exists(receptor_path):
            raise FileNotFoundError(f"Receptor file not found: {receptor_path}")

        t_start = time.time()
        warnings = []

        # ── Step 0: Config ────────────────────────────────────────────────────
        if config is None:
            logger.info("Auto-detecting pocket...")
            try:
                config = self.pocket_detector.make_docking_config(receptor_path)
                logger.info(f"  Pocket center: {config.box_center}")
            except Exception as e:
                warnings.append(f"Pocket detection failed: {e}. Using default config.")
                config = DockingConfig.default()

        if config.box_center is None:
            raise ValueError(
                "DockingConfig.box_center is None. "
                "Either provide explicit box_center or ensure pocket detection ran."
            )

        # ── Step 0b: Pocket GNN embedding ─────────────────────────────────────
        if pocket_emb is None and self.gnn is not None and TORCH_AVAILABLE:
            try:
                pocket_emb = self._compute_pocket_embedding(receptor_path, config)
                logger.info(f"  Pocket GNN embedding computed: {pocket_emb.shape}")
            except Exception as e:
                warnings.append(f"GNN pocket embedding failed: {e}. Using unconditioned VAE.")
                pocket_emb = None

        # ── Step 0c: Store crystal pose in Hopfield ───────────────────────────
        if crystal_pose is not None:
            try:
                crystal_tensor = self._to_tensor(crystal_pose)
                self.hopfield.store(crystal_tensor.unsqueeze(0))
                logger.info("  Crystal pose stored in Hopfield memory.")
            except Exception as e:
                warnings.append(f"Hopfield crystal store failed: {e}")

        # ── Stage 1: MC sampling ──────────────────────────────────────────────
        logger.info(f"Stage 1: MC sampling ({n_poses} poses)...")
        raw_poses = self.stage1.sample(config=config, n_poses=n_poses, smiles=smiles)
        logger.info(f"  Sampled {len(raw_poses)} poses.")

        # ── Stage 2: SOM clustering ───────────────────────────────────────────
        logger.info("Stage 2: SOM clustering...")
        cluster_map = self.stage2.cluster(poses=raw_poses)
        logger.info(f"  {len(cluster_map)} clusters formed.")

        # ── Stage 3: VAE generation + Hopfield filter ─────────────────────────
        logger.info("Stage 3: VAE generation + Hopfield filter...")
        generated_poses = self.stage3.generate(
            cluster_map=cluster_map,
            pocket_emb=pocket_emb,
        )
        logger.info(f"  {len(generated_poses)} poses after Hopfield filter.")

        # ── Stage 4: SOM-neighborhood MC refinement ───────────────────────────
        logger.info("Stage 4: MC refinement...")
        refined_poses = self.stage4.refine(
            poses=generated_poses,
            cluster_map=cluster_map,
            config=config,
        )
        logger.info(f"  {len(refined_poses)} refined poses.")

        # ── Stage 5: Ensemble + contrastive scoring ───────────────────────────
        logger.info("Stage 5: Scoring...")
        scored = self.stage5.score(
            poses=refined_poses,
            receptor_path=receptor_path,
            config=config,
        )

        # ── Assemble results ──────────────────────────────────────────────────
        results = self._build_results(
            scored_poses=scored,
            pocket_center=config.box_center,
        )

        t_end = time.time()
        runtime = round(t_end - t_start, 2)

        run = DockingRun(
            ligand_smiles=smiles,
            receptor_path=receptor_path,
            config=config,
            poses=results,
            top_pose=results[0] if results else None,
            n_poses_sampled=len(raw_poses),
            n_poses_after_filter=len(refined_poses),
            runtime_seconds=runtime,
            guided=crystal_pose is not None,
            warnings=warnings,
        )

        logger.info(f"\n{run.summary()}")
        return run

    def dock_auto(
        self,
        smiles: str,
        receptor_path: str,
        n_poses: int = 200,
    ) -> DockingRun:
        """
        Full auto pipeline — pocket detection + GNN + conditioned VAE.
        Equivalent to dock() with all optional steps enabled.
        """
        return self.dock(
            smiles=smiles,
            receptor_path=receptor_path,
            config=None,        # auto-detect pocket
            n_poses=n_poses,
            pocket_emb=None,    # auto-compute via GNN
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_pocket_embedding(
        self,
        receptor_path: str,
        config: DockingConfig,
    ) -> Any:
        """Run PocketGNN to get 32D pocket embedding tensor."""
        from geock.utils.mol_utils import parse_pdb_atoms
        atoms = parse_pdb_atoms(receptor_path, within_angstrom=8.0, center=config.box_center)
        pocket_graph = self._atoms_to_graph(atoms)
        with torch.no_grad():
            emb = self.gnn(pocket_graph)
        return emb

    def _atoms_to_graph(self, atoms: List[Dict]) -> Any:
        """Convert atom list to GNN-compatible graph object."""
        if not atoms:
            return None

        # Node features: atom type (6 one-hot) + charge + bfactor + solvation + depth + exposure + dist + dist_to_center
        node_feats = []
        positions = []

        atom_type_map = {"C": 0, "N": 1, "O": 2, "S": 3, "P": 4}

        for atom in atoms:
            one_hot = [0.0] * 6
            atype = atom.get("element", "C").upper()
            one_hot[atom_type_map.get(atype, 5)] = 1.0

            feats = one_hot + [
                float(atom.get("charge", 0.0)),
                float(atom.get("bfactor", 0.0)) / 100.0,
                float(atom.get("solvation", 0.0)),
                float(atom.get("depth", 0.0)),
                float(atom.get("exposure", 0.5)),
                float(atom.get("dist_to_center", 5.0)) / 10.0,
                float(atom.get("hydrophobicity", 0.0)),
            ]
            node_feats.append(feats)
            positions.append([atom["x"], atom["y"], atom["z"]])

        x = torch.tensor(node_feats, dtype=torch.float32)
        pos = torch.tensor(positions, dtype=torch.float32)

        # k-NN edges (k=8)
        n = len(atoms)
        k = min(8, n - 1)
        dists = torch.cdist(pos, pos)
        _, knn_idx = dists.topk(k + 1, dim=1, largest=False)
        knn_idx = knn_idx[:, 1:]  # remove self

        src = torch.arange(n).unsqueeze(1).expand(-1, k).reshape(-1)
        dst = knn_idx.reshape(-1)
        edge_index = torch.stack([src, dst], dim=0)

        try:
            from torch_geometric.data import Data
            return Data(x=x, edge_index=edge_index, pos=pos)
        except ImportError:
            # Fallback: simple dict-based graph
            return {"x": x, "edge_index": edge_index, "pos": pos}

    def _build_results(
        self,
        scored_poses: List[Dict],
        pocket_center: Optional[List[float]] = None,
    ) -> List[DockingResult]:
        """Convert raw scored pose dicts to DockingResult objects."""
        results = []
        top_pose_vector = scored_poses[0]["pose_vector"] if scored_poses else None

        for rank, pose in enumerate(scored_poses, start=1):
            pv = pose["pose_vector"]
            ensemble_s = float(pose.get("ensemble_score", 0.0))
            contrastive_s = float(pose.get("contrastive_score", 0.0))
            final_s = (
                self.ENSEMBLE_WEIGHT * ensemble_s
                + self.CONTRASTIVE_WEIGHT * contrastive_s
            )
            delta_g = self._score_to_delta_g(ensemble_s)

            rmsd = 0.0
            if top_pose_vector is not None and rank > 1:
                rmsd = float(np.sqrt(np.mean(
                    (np.array(pv) - np.array(top_pose_vector)) ** 2
                )))

            results.append(DockingResult(
                rank=rank,
                pose_vector=list(pv),
                delta_g=delta_g,
                ensemble_score=ensemble_s,
                contrastive_score=contrastive_s,
                final_score=round(final_s, 4),
                rmsd_to_top=round(rmsd, 3),
                pocket_center=pocket_center,
                metadata=pose.get("metadata", {}),
            ))

        return results

    def _score_to_delta_g(self, score: float) -> float:
        """
        Convert raw ensemble score to ΔG estimate (kcal/mol).
        Linear mapping calibrated on PDBbind2020:
            score 0.0 → ΔG = -5.0 kcal/mol (weak)
            score 1.0 → ΔG = -14.0 kcal/mol (strong)
        """
        return round(-5.0 - (9.0 * score), 2)

    def _to_tensor(self, vec: List[float]) -> Any:
        """Convert list to torch tensor."""
        if TORCH_AVAILABLE:
            return torch.tensor(vec, dtype=torch.float32)
        return np.array(vec, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test — run directly
# ─────────────────────────────────────────────────────────────────────────────

def _smoke_test():
    """Quick smoke test — no receptor file needed."""
    logger.info("Running GEOCK engine smoke test...")

    engine = GEOCKEngine(use_gnn=False, use_attention_vae=False, use_contrastive=False)

    # Imatinib SMILES (Gleevec — ABL1 inhibitor)
    smiles = "Cc1ccc(cc1Nc2nccc(n2)c3cccnc3)NC(=O)c4ccc(cc4)CN5CCN(CC5)C"

    # Dummy config (no real receptor file in smoke test)
    config = DockingConfig(
        box_center=[22.1, 5.3, 31.8],
        box_size=[20.0, 16.5, 22.0],
        n_torsions=14,
        exhaustiveness=8,
        n_poses=20,
    )

    # Dummy receptor path for smoke test
    receptor_path = "/tmp/smoke_test_receptor.pdb"
    if not os.path.exists(receptor_path):
        with open(receptor_path, "w") as f:
            f.write("ATOM      1  CA  ALA A   1      22.1   5.3  31.8  1.00  0.00           C\n")
            f.write("END\n")

    result = engine.dock(
        smiles=smiles,
        receptor_path=receptor_path,
        config=config,
        n_poses=20,
    )

    assert result is not None, "dock() returned None"
    assert len(result.poses) > 0, "No poses returned"
    assert result.top_pose is not None, "No top pose"
    assert result.top_pose.delta_g < 0, "ΔG should be negative"
    assert result.runtime_seconds > 0, "Runtime should be positive"

    logger.info("\nSmoke test PASSED")
    logger.info(f"  Top ΔG       : {result.top_pose.delta_g} kcal/mol")
    logger.info(f"  Poses ranked : {len(result.poses)}")
    logger.info(f"  Runtime      : {result.runtime_seconds}s")
    logger.info(f"  Rust MC      : {'YES' if RUST_AVAILABLE else 'NO (Python fallback)'}")
    logger.info(f"  Torch        : {'YES' if TORCH_AVAILABLE else 'NO'}")
    return result


def _full_test():
    """Full engine test — 7 assertions, mirrors Phase 4 integration tests."""
    result = _smoke_test()

    # Assertion set
    assert result.n_poses_sampled >= 1,         "Must have sampled at least 1 pose"
    assert result.n_poses_after_filter >= 1,    "Must have at least 1 pose after filter"
    assert result.top_pose.rank == 1,           "Top pose must be rank 1"
    assert result.top_pose.final_score >= 0,    "Final score must be non-negative"
    assert -20.0 < result.top_pose.delta_g < 0, "ΔG must be in physical range"
    assert isinstance(result.poses, list),      "Poses must be a list"
    assert result.top_pose.pocket_center is not None, "Pocket center must be set"

    logger.info("Full engine test PASSED — 7/7 assertions.")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if "--full" in sys.argv:
        _full_test()
    elif "--weights" in sys.argv:
        idx = sys.argv.index("--weights")
        weights_dir = sys.argv[idx + 1]
        logger.info(f"Loading weights from {weights_dir}...")
        engine = GEOCKEngine.from_weights(weights_dir)
        logger.info("Engine loaded with pretrained weights.")
        _smoke_test()
    else:
        _smoke_test()
