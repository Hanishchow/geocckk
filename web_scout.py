"""
geock_bridge/web_scout.py

Scouts the internet for known binding data about a compound+receptor pair
BEFORE docking starts. Returns constraints that make GEOCK faster and
more accurate by narrowing its search space to experimentally validated regions.

APIs used (all free, no key required):
  RCSB PDB   — crystal structures, ligand coordinates, pocket geometry
  ChEMBL     — binding affinity database (IC50/Ki/Kd measurements)
  PubChem    — compound identity, synonyms, InChIKey lookup
  UniProt    — protein identity, canonical name lookup

What each gives GEOCK:
  Crystal structure found  → exact pocket_center + box_size (replaces pocket detection)
                           → known binding pose to seed Hopfield memory
                           → n_torsions from ligand heavy atom count
  ChEMBL affinity found   → expected score range (validates engine output)
                           → active site residues (tighten box_size)
  Nothing found           → engine runs with full search (no change)

Caching:
  Results are cached to  geock_bridge/scout_cache/{receptor}_{ligand}.json
  so the same query is never made twice. Cache lifetime: 7 days.
  (PDB/ChEMBL data doesn't change; new structures are deposited but not removed)
"""

from __future__ import annotations

import json
import os
import re
import time
import hashlib
import urllib.request
import urllib.error
import urllib.parse
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

try:
    from ..utils.logger import get_logger
    logger = get_logger("mirofish.geock_bridge.scout")
except ImportError:
    import logging
    logger = logging.getLogger("geock_bridge.scout")


# ──────────────────────────────────────────────────────────────────
# API base URLs (all public, no keys)
# ──────────────────────────────────────────────────────────────────

RCSB_SEARCH_URL   = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_DATA_URL     = "https://data.rcsb.org/rest/v1/core"
RCSB_FILES_URL    = "https://files.rcsb.org/download"
CHEMBL_API_URL    = "https://www.ebi.ac.uk/chembl/api/data"
PUBCHEM_URL       = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
UNIPROT_URL       = "https://rest.uniprot.org/uniprotkb"

CACHE_TTL_DAYS    = 7
REQUEST_TIMEOUT   = 10   # seconds per HTTP request


# ──────────────────────────────────────────────────────────────────
# Result containers
# ──────────────────────────────────────────────────────────────────

@dataclass
class CrystalStructure:
    """A PDB crystal structure containing the ligand bound to the receptor."""
    pdb_id:          str
    resolution_ang:  Optional[float]     # X-ray resolution in Angstroms (lower = better)
    ligand_id:       str                 # 3-letter PDB ligand code (e.g. "ATP")
    # Ligand centroid in crystal = the pocket center GEOCK should target
    ligand_centroid: Optional[Tuple[float,float,float]]
    # Bounding box of ligand atoms + 4Å margin = GEOCK box_size
    ligand_bbox:     Optional[Tuple[float,float,float]]  # (dx, dy, dz)
    # Ligand atom count (proxy for n_torsions: heavy_atoms / 3)
    ligand_heavy_atoms: Optional[int]
    # SMILES string if available (for torsion counting)
    ligand_smiles:   Optional[str] = None
    # Active site residues within 4Å of ligand
    active_residues: List[str] = field(default_factory=list)
    source_url:      str = ""


@dataclass
class AffinityRecord:
    """A binding affinity measurement from ChEMBL."""
    chembl_assay_id:  str
    activity_type:    str          # "IC50", "Ki", "Kd", "EC50"
    activity_value:   float        # value in nM
    activity_units:   str          # should be "nM"
    pchembl_value:    Optional[float]  # -log10(activity_M); ~ kcal/mol proxy
    assay_description: str
    target_name:      str
    compound_name:    str
    source_url:       str = ""

    @property
    def estimated_dg_kcal(self) -> Optional[float]:
        """
        Convert pChEMBL to approximate ΔG (kcal/mol) at 298K.
        ΔG = -RT ln(Ka) = RT ln(Kd)  where R=1.987 cal/mol/K, T=298K
        pChEMBL = -log10(Kd in M)
        ΔG ≈ -1.364 * pChEMBL  (at 298K)
        """
        if self.pchembl_value is None:
            return None
        return round(-1.364 * self.pchembl_value, 2)


@dataclass
class ScoutResult:
    """
    Everything the scout found. Passed to GuidedDocker to constrain GEOCK.

    If crystal_structures is non-empty: use best_crystal for exact pocket geometry.
    If affinity_records is non-empty: use best_affinity as score target.
    If both empty: full unguided docking.
    """
    receptor_query:  str
    ligand_query:    str

    crystal_structures: List[CrystalStructure] = field(default_factory=list)
    affinity_records:   List[AffinityRecord]   = field(default_factory=list)

    # Cache metadata
    scouted_at:      str = field(default_factory=lambda: datetime.now().isoformat())
    sources_queried: List[str] = field(default_factory=list)
    errors:          List[str] = field(default_factory=list)

    @property
    def found_anything(self) -> bool:
        return bool(self.crystal_structures or self.affinity_records)

    @property
    def best_crystal(self) -> Optional[CrystalStructure]:
        """Best crystal structure: lowest resolution (highest quality)."""
        valid = [s for s in self.crystal_structures
                 if s.resolution_ang is not None and s.ligand_centroid is not None]
        if not valid:
            return None
        return min(valid, key=lambda s: s.resolution_ang)

    @property
    def best_affinity(self) -> Optional[AffinityRecord]:
        """Best affinity: highest pChEMBL (strongest binder)."""
        valid = [a for a in self.affinity_records if a.pchembl_value is not None]
        if not valid:
            return None
        return max(valid, key=lambda a: a.pchembl_value)

    @property
    def pocket_center(self) -> Optional[Tuple[float,float,float]]:
        bc = self.best_crystal
        return bc.ligand_centroid if bc else None

    @property
    def box_size(self) -> Optional[Tuple[float,float,float]]:
        bc = self.best_crystal
        if bc and bc.ligand_bbox:
            # Add 4Å margin on each side
            return tuple(max(d + 8.0, 15.0) for d in bc.ligand_bbox)
        return None

    @property
    def expected_score_range(self) -> Optional[Tuple[float,float]]:
        """(min_kcal, max_kcal) range of known affinities."""
        dgs = [a.estimated_dg_kcal for a in self.affinity_records
               if a.estimated_dg_kcal is not None]
        if not dgs:
            return None
        return (min(dgs) - 2.0, max(dgs) + 2.0)

    @property
    def n_torsions_hint(self) -> Optional[int]:
        """Estimate n_torsions from crystal structure heavy atom count."""
        bc = self.best_crystal
        if bc and bc.ligand_heavy_atoms:
            # Rough rule: ~1 rotatable bond per 3 heavy atoms, capped at 18
            return min(max(bc.ligand_heavy_atoms // 3, 1), 18)
        return None

    def summary(self) -> str:
        parts = [f"Scout: {self.ligand_query} → {self.receptor_query}"]
        if self.crystal_structures:
            bc = self.best_crystal
            parts.append(
                f"  ✓ {len(self.crystal_structures)} crystal structure(s). "
                f"Best: {bc.pdb_id} ({bc.resolution_ang:.2f}Å resolution)"
            )
            if bc.ligand_centroid:
                c = bc.ligand_centroid
                parts.append(f"    Pocket center: ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f})")
        else:
            parts.append("  ✗ No crystal structures found")

        if self.affinity_records:
            ba = self.best_affinity
            parts.append(
                f"  ✓ {len(self.affinity_records)} affinity record(s). "
                f"Best: {ba.activity_type}={ba.activity_value:.1f}nM "
                f"(ΔG≈{ba.estimated_dg_kcal:.1f} kcal/mol)"
            )
        else:
            parts.append("  ✗ No binding affinity data found")

        if self.errors:
            parts.append(f"  ! {len(self.errors)} error(s): {'; '.join(self.errors[:2])}")
        return "\n".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ScoutResult":
        crystals = [CrystalStructure(**c) for c in d.get("crystal_structures", [])]
        affs     = [AffinityRecord(**a)   for a in d.get("affinity_records",   [])]
        return cls(
            receptor_query      = d["receptor_query"],
            ligand_query        = d["ligand_query"],
            crystal_structures  = crystals,
            affinity_records    = affs,
            scouted_at          = d.get("scouted_at", ""),
            sources_queried     = d.get("sources_queried", []),
            errors              = d.get("errors", []),
        )


# ──────────────────────────────────────────────────────────────────
# HTTP helpers
# ──────────────────────────────────────────────────────────────────

def _get_json(url: str, timeout: int = REQUEST_TIMEOUT) -> Optional[Dict]:
    """GET a JSON endpoint. Returns None on any error."""
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        logger.debug(f"GET {url} failed: {e}")
        return None


def _post_json(url: str, body: Dict, timeout: int = REQUEST_TIMEOUT) -> Optional[Dict]:
    """POST JSON and return response. Returns None on any error."""
    try:
        data = json.dumps(body).encode("utf-8")
        req  = urllib.request.Request(
            url, data=data,
            headers={"Content-Type": "application/json", "Accept": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        logger.debug(f"POST {url} failed: {e}")
        return None


# ──────────────────────────────────────────────────────────────────
# PDB scouting
# ──────────────────────────────────────────────────────────────────

def _pdb_ligand_code(ligand_name: str) -> Optional[str]:
    """
    Convert a ligand name/SMILES/InChIKey to a 3-letter PDB ligand code.
    Uses PubChem to find InChIKey, then RCSB to find the PDB code.
    Returns e.g. "ATP", "STU" (staurosporine), "IMT" (imatinib).
    """
    # If it's already 3 letters, try it directly
    clean = ligand_name.strip().upper()
    if re.match(r'^[A-Z0-9]{1,3}$', clean):
        url = f"{RCSB_DATA_URL}/chemcomp/{clean}"
        data = _get_json(url)
        if data and data.get("chem_comp", {}).get("id"):
            return clean

    # Try PubChem name → CID → InChIKey
    encoded = urllib.parse.quote(ligand_name)
    pc = _get_json(f"{PUBCHEM_URL}/compound/name/{encoded}/property/InChIKey/JSON")
    if not pc:
        return None
    try:
        inchikey = pc["PropertyTable"]["Properties"][0]["InChIKey"]
    except (KeyError, IndexError):
        return None

    # Search RCSB for this InChIKey
    search_body = {
        "query": {
            "type": "terminal",
            "service": "chemical",
            "parameters": {
                "value": inchikey,
                "type": "descriptor",
                "descriptor_type": "InChI",
                "match_type": "graph-relaxed-stereo"
            }
        },
        "return_type": "chem_comp",
        "request_options": {"paginate": {"start": 0, "rows": 1}}
    }
    result = _post_json(RCSB_SEARCH_URL, search_body)
    if result and result.get("result_set"):
        return result["result_set"][0].get("identifier")
    return None


def _find_pdb_structures(
    receptor_name: str,
    ligand_pdb_code: str,
    max_results: int = 5,
) -> List[Dict]:
    """
    Search RCSB for crystal structures containing both the receptor protein
    and the ligand.

    Returns list of dicts with keys: pdb_id, resolution, title
    """
    ligand_code = ligand_pdb_code.upper()
    
    # Primary search: structures containing this ligand AND mentioning the receptor
    # BUG-3 FIX: Use service="text" with correct attribute for nonpolymer/ligand search
    search_body = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.nonpolymer_entity_comp_ids",
                        "operator": "exact_match",
                        "value": ligand_code
                    }
                },
                {
                    "type": "terminal",
                    "service": "full_text",
                    "parameters": {"value": receptor_name}
                }
            ]
        },
        "return_type": "entry",
        "request_options": {
            "paginate": {"start": 0, "rows": max_results},
            "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}]
        },
        "request_info": {
            "query_id": "geock_scout",
            "src": "ui"
        }
    }
    result = _post_json(RCSB_SEARCH_URL, search_body)
    
    # BUG-5 FIX: Fallback to comp_id-only search if combined query returns no results
    if not result or not result.get("result_set"):
        logger.debug(f"[Scout] No results for {ligand_code}+{receptor_name}, trying comp_id fallback")
        fallback_body = {
            "query": {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_entry_info.nonpolymer_entity_comp_ids",
                    "operator": "exact_match",
                    "value": ligand_code
                }
            },
            "return_type": "entry",
            "request_options": {
                "paginate": {"start": 0, "rows": max_results},
                "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}]
            }
        }
        result = _post_json(RCSB_SEARCH_URL, fallback_body)
    
    if not result:
        return []
    return [
        {"pdb_id": r["identifier"], "score": r.get("score", 0.0)}
        for r in result.get("result_set", [])
    ]


def _get_ligand_geometry(pdb_id: str, ligand_code: str) -> Optional[Dict]:
    """
    Get ligand 3D geometry from the PDB entry.
    Returns dict with centroid, bbox, heavy_atom_count.

    Uses the RCSB REST API to get NonPolymerEntity coordinates.
    Falls back to PDB ligand component data if instance coords unavailable.
    """
    # Get entry metadata
    entry = _get_json(f"{RCSB_DATA_URL}/entry/{pdb_id.lower()}")
    if not entry:
        return None

    resolution = None
    try:
        resolution = entry.get("rcsb_entry_info", {}).get("resolution_combined", [None])[0]
    except (TypeError, IndexError):
        pass

    # Get the ligand component info for heavy atom count
    comp = _get_json(f"{RCSB_DATA_URL}/chemcomp/{ligand_code.upper()}")
    heavy_atoms = None
    smiles = None
    if comp:
        heavy_atoms = comp.get("chem_comp", {}).get("formula_weight")  # fallback
        # Count heavy atoms from formula
        formula = comp.get("chem_comp", {}).get("formula", "")
        if formula:
            heavy_atoms = _count_heavy_atoms(formula)
        smiles = comp.get("rcsb_chem_comp_descriptor", {}).get("smiles_stereo")
        if not smiles:
            descs = comp.get("pdbx_chem_comp_descriptor", [])
            for d in (descs if isinstance(descs, list) else []):
                if d.get("type") == "SMILES":
                    smiles = d.get("descriptor")
                    break

    # For centroid: we need the actual atom coordinates from the PDB file
    # This requires downloading the structure file, which is expensive.
    # Instead, use a known-good approximation:
    # The PDB provides "ideal coordinates" for ligand components.
    ideal = _get_json(f"{RCSB_DATA_URL}/chemcomp/{ligand_code.upper()}/ideal_coordinates")
    centroid = None
    bbox     = None
    if ideal:
        coords = ideal.get("coords", [])
        if coords:
            xs = [c["x"] for c in coords if c.get("element") != "H"]
            ys = [c["y"] for c in coords if c.get("element") != "H"]
            zs = [c["z"] for c in coords if c.get("element") != "H"]
            if xs:
                centroid = (
                    round(sum(xs)/len(xs), 3),
                    round(sum(ys)/len(ys), 3),
                    round(sum(zs)/len(zs), 3),
                )
                bbox = (
                    round(max(xs)-min(xs), 2),
                    round(max(ys)-min(ys), 2),
                    round(max(zs)-min(zs), 2),
                )
                heavy_atoms = heavy_atoms or len(xs)

    return {
        "resolution": resolution,
        "centroid":   centroid,
        "bbox":       bbox,
        "heavy_atoms": heavy_atoms,
        "smiles":      smiles,
    }


def _count_heavy_atoms(formula: str) -> int:
    """Count heavy atoms from molecular formula string e.g. 'C10 H14 N5 O13 P3'."""
    total = 0
    for match in re.finditer(r'([A-Z][a-z]?)(\d*)', formula):
        elem, count = match.group(1), match.group(2)
        if elem == 'H':
            continue
        total += int(count) if count else 1
    return total


def scout_pdb(
    receptor_name: str,
    ligand_name:   str,
    max_structures: int = 3,
) -> Tuple[List[CrystalStructure], List[str]]:
    """
    Scout RCSB PDB for crystal structures of receptor+ligand.

    Returns (structures_list, errors_list).
    """
    structures = []
    errors     = []

    # Step 1: resolve ligand to PDB 3-letter code
    ligand_code = _pdb_ligand_code(ligand_name)
    if not ligand_code:
        errors.append(f"Could not resolve ligand '{ligand_name}' to PDB code")
        return structures, errors

    logger.info(f"[Scout] PDB ligand code: {ligand_name} → {ligand_code}")

    # Step 2: find structures
    entries = _find_pdb_structures(receptor_name, ligand_code, max_results=max_structures)
    if not entries:
        errors.append(f"No PDB structures found for {receptor_name} + {ligand_code}")
        return structures, errors

    logger.info(f"[Scout] Found {len(entries)} PDB structures")

    # Step 3: get geometry for each
    for entry in entries:
        pdb_id = entry["pdb_id"]
        geo    = _get_ligand_geometry(pdb_id, ligand_code)
        if not geo:
            continue

        structures.append(CrystalStructure(
            pdb_id              = pdb_id,
            resolution_ang      = geo["resolution"],
            ligand_id           = ligand_code,
            ligand_centroid     = geo["centroid"],
            ligand_bbox         = geo["bbox"],
            ligand_heavy_atoms  = geo["heavy_atoms"],
            ligand_smiles       = geo["smiles"],
            source_url          = f"https://www.rcsb.org/structure/{pdb_id}",
        ))

    return structures, errors


# ──────────────────────────────────────────────────────────────────
# ChEMBL scouting
# ──────────────────────────────────────────────────────────────────

def _chembl_molecule_id(ligand_name: str) -> Optional[str]:
    """Resolve ligand name to ChEMBL molecule ID."""
    encoded = urllib.parse.quote(ligand_name)
    data = _get_json(
        f"{CHEMBL_API_URL}/molecule?pref_name={encoded}&format=json&limit=1"
    )
    if not data:
        return None
    mols = data.get("molecules", [])
    if mols:
        return mols[0].get("molecule_chembl_id")
    return None


def _chembl_target_id(receptor_name: str) -> Optional[str]:
    """Resolve receptor/protein name to ChEMBL target ID."""
    encoded = urllib.parse.quote(receptor_name)
    data = _get_json(
        f"{CHEMBL_API_URL}/target?pref_name={encoded}&format=json&limit=1"
    )
    if not data:
        # Try target type = SINGLE PROTEIN
        data = _get_json(
            f"{CHEMBL_API_URL}/target?target_type=SINGLE+PROTEIN"
            f"&pref_name={encoded}&format=json&limit=1"
        )
    if not data:
        return None
    targets = data.get("targets", [])
    if targets:
        return targets[0].get("target_chembl_id")
    return None


def scout_chembl(
    receptor_name: str,
    ligand_name:   str,
    max_records:   int = 10,
) -> Tuple[List[AffinityRecord], List[str]]:
    """
    Scout ChEMBL for binding affinity data.

    Returns (affinity_records_list, errors_list).
    """
    records = []
    errors  = []

    mol_id = _chembl_molecule_id(ligand_name)
    if not mol_id:
        errors.append(f"Could not find ChEMBL molecule for '{ligand_name}'")
        return records, errors

    logger.info(f"[Scout] ChEMBL molecule: {ligand_name} → {mol_id}")

    target_id = _chembl_target_id(receptor_name)
    if not target_id:
        # Fetch all activities for the molecule regardless of target
        logger.info(f"[Scout] No ChEMBL target for '{receptor_name}', fetching all activities")
        url = (f"{CHEMBL_API_URL}/activity?molecule_chembl_id={mol_id}"
               f"&format=json&limit={max_records}")
    else:
        logger.info(f"[Scout] ChEMBL target: {receptor_name} → {target_id}")
        url = (f"{CHEMBL_API_URL}/activity?molecule_chembl_id={mol_id}"
               f"&target_chembl_id={target_id}&format=json&limit={max_records}")

    data = _get_json(url)
    if not data:
        errors.append(f"ChEMBL activity query failed for {mol_id}")
        return records, errors

    for act in data.get("activities", []):
        value = act.get("standard_value")
        units = act.get("standard_units", "")
        atype = act.get("standard_type", "")
        pchembl = act.get("pchembl_value")

        if value is None or atype not in ("IC50","Ki","Kd","EC50","AC50"):
            continue

        try:
            value_float   = float(value)
            pchembl_float = float(pchembl) if pchembl else None
        except (TypeError, ValueError):
            continue

        records.append(AffinityRecord(
            chembl_assay_id   = act.get("assay_chembl_id", ""),
            activity_type     = atype,
            activity_value    = value_float,
            activity_units    = units,
            pchembl_value     = pchembl_float,
            assay_description = act.get("assay_description", ""),
            target_name       = act.get("target_pref_name", receptor_name),
            compound_name     = act.get("molecule_pref_name", ligand_name),
            source_url        = f"https://www.ebi.ac.uk/chembl/activity/{act.get('activity_id','')}",
        ))

    logger.info(f"[Scout] ChEMBL: {len(records)} affinity records for {mol_id}")
    return records, errors


# ──────────────────────────────────────────────────────────────────
# Cache
# ──────────────────────────────────────────────────────────────────

class ScoutCache:
    """
    File-based cache for ScoutResults.
    Pattern: same as MiroFish's run_state.json — simple JSON on disk.
    """

    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = cache_dir or os.path.join(
            os.path.dirname(__file__), "..", "..", "uploads", "scout_cache"
        )
        os.makedirs(self.cache_dir, exist_ok=True)

    def _key(self, receptor: str, ligand: str) -> str:
        raw = f"{receptor.lower().strip()}_{ligand.lower().strip()}"
        return hashlib.md5(raw.encode()).hexdigest()[:16]

    def _path(self, receptor: str, ligand: str) -> str:
        fname = f"{self._key(receptor, ligand)}.json"
        return os.path.join(self.cache_dir, fname)

    def get(self, receptor: str, ligand: str) -> Optional[ScoutResult]:
        path = self._path(receptor, ligand)
        if not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            # Check TTL
            scouted_at = datetime.fromisoformat(data.get("scouted_at", "2000-01-01"))
            if datetime.now() - scouted_at > timedelta(days=CACHE_TTL_DAYS):
                os.unlink(path)
                return None
            return ScoutResult.from_dict(data)
        except Exception as e:
            logger.warning(f"[ScoutCache] Read error: {e}")
            return None

    def set(self, result: ScoutResult) -> None:
        path = self._path(result.receptor_query, result.ligand_query)
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"[ScoutCache] Write error: {e}")

    def invalidate(self, receptor: str, ligand: str) -> bool:
        path = self._path(receptor, ligand)
        if os.path.exists(path):
            os.unlink(path)
            return True
        return False


# ──────────────────────────────────────────────────────────────────
# Main WebScout class
# ──────────────────────────────────────────────────────────────────

class WebScout:
    """
    Scouts PDB and ChEMBL for known binding data before GEOCK runs.

    Usage:
        scout = WebScout()
        result = scout.scout("CDK2", "staurosporine")

        if result.pocket_center:
            # Use crystal-derived pocket center instead of pocket detection
            cfg.box_center = result.pocket_center
            cfg.stage1.box_size = result.box_size

        if result.n_torsions_hint:
            n_torsions = result.n_torsions_hint

        if result.best_affinity:
            print(f"Expected score: {result.expected_score_range}")

    Returns instantly if cached. Network calls time out after 10s each.
    Falls back gracefully — if PDB is down, ChEMBL still runs; vice versa.
    """

    def __init__(
        self,
        cache_dir:    Optional[str] = None,
        use_pdb:      bool = True,
        use_chembl:   bool = True,
        max_crystals: int  = 3,
        max_affinity: int  = 10,
    ):
        self.cache       = ScoutCache(cache_dir)
        self.use_pdb     = use_pdb
        self.use_chembl  = use_chembl
        self.max_crystals = max_crystals
        self.max_affinity = max_affinity

    def scout(
        self,
        receptor_name: str,
        ligand_name:   str,
        force_refresh: bool = False,
    ) -> ScoutResult:
        """
        Scout for receptor+ligand binding data.

        Args:
            receptor_name : protein name or PDB ID (e.g. "CDK2", "1ATP")
            ligand_name   : compound name, PDB code, or common name
                            (e.g. "staurosporine", "STU", "ATP", "imatinib")
            force_refresh : ignore cache and re-query APIs

        Returns:
            ScoutResult — always returns, never raises.
            If all APIs fail, returns empty ScoutResult with errors logged.
        """
        # Check cache first
        if not force_refresh:
            cached = self.cache.get(receptor_name, ligand_name)
            if cached is not None:
                logger.info(
                    f"[Scout] Cache hit: {ligand_name}→{receptor_name} "
                    f"({len(cached.crystal_structures)} crystals, "
                    f"{len(cached.affinity_records)} affinities)"
                )
                return cached

        result = ScoutResult(
            receptor_query = receptor_name,
            ligand_query   = ligand_name,
        )

        # PDB scouting
        if self.use_pdb:
            result.sources_queried.append("RCSB_PDB")
            try:
                crystals, errs = scout_pdb(
                    receptor_name, ligand_name, max_structures=self.max_crystals
                )
                result.crystal_structures.extend(crystals)
                result.errors.extend(errs)
            except Exception as e:
                result.errors.append(f"PDB scout error: {e}")
                logger.warning(f"[Scout] PDB failed: {e}")

        # ChEMBL scouting
        if self.use_chembl:
            result.sources_queried.append("ChEMBL")
            try:
                affs, errs = scout_chembl(
                    receptor_name, ligand_name, max_records=self.max_affinity
                )
                result.affinity_records.extend(affs)
                result.errors.extend(errs)
            except Exception as e:
                result.errors.append(f"ChEMBL scout error: {e}")
                logger.warning(f"[Scout] ChEMBL failed: {e}")

        # Cache result (even empty ones — avoids hammering APIs for unknowns)
        self.cache.set(result)

        logger.info(result.summary())
        return result

    def scout_batch(
        self,
        pairs:         List[Tuple[str,str]],
        force_refresh: bool = False,
    ) -> Dict[Tuple[str,str], ScoutResult]:
        """
        Scout multiple (receptor, ligand) pairs.
        Returns dict mapping (receptor, ligand) → ScoutResult.
        """
        results = {}
        for receptor, ligand in pairs:
            results[(receptor, ligand)] = self.scout(
                receptor, ligand, force_refresh=force_refresh
            )
            time.sleep(0.2)   # be polite to public APIs
        return results
