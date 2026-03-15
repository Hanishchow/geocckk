# GEOCK × MiroFish Integration Bridge

> Molecular docking results → knowledge graph → social simulation → prediction report

## What this does

GEOCK docks compounds against protein targets (neural-hybrid engine).  
MiroFish simulates how the scientific community reacts to those results.  
This bridge connects the two.

**Three capabilities:**

| Capability | Description |
|---|---|
| **Web Scout** | Queries RCSB PDB + ChEMBL *before* docking for known crystal structures and affinity data. Crystal coordinates become exact pocket constraints for GEOCK — no pocket detection step needed. |
| **Guided Docking** | Uses scout data to constrain GEOCK's search space: exact `box_center`, tight `box_size`, correct `n_torsions`, Hopfield memory seeded with crystal pose. Falls back gracefully when no data found. |
| **Discovery Simulation** | Takes docking results and builds a MiroFish social simulation: researcher, pharma, regulatory, and investor agents debate whether the compound is worth developing. ReportAgent generates a prediction report. |

## Files

```
backend/app/services/geock_bridge/
    web_scout.py          — RCSB PDB + ChEMBL scouting, 7-day cache
    guided_dock.py        — constraint builder, GuidedDockingSession
    campaign_runner.py    — parallel docking campaigns (ThreadPoolExecutor)
    zep_docking_writer.py — GEOCK results → Zep knowledge graph
    discovery_simulation.py — seed text + MiroFish project builder
    __init__.py           — exports

backend/app/api/
    docking.py            — Flask routes at /api/docking/*
```

## Setup

### 1. Requirements (add to `backend/requirements.txt`)
```
# Existing MiroFish requirements stay as-is.
# GEOCK bridge adds no new dependencies — uses only stdlib urllib + numpy.
# GEOCK itself (optional — bridge stubs results if not installed):
#   pip install -e /path/to/geock
```

### 2. Environment variable
Add to `.env`:
```
GEOCK_WEIGHTS_DIR=geock/weights/
```

### 3. Start MiroFish as normal
```bash
npm run dev
```
The `/api/docking/*` routes are live automatically.

## API Quick Reference

### Scout before docking
```bash
curl -X POST http://localhost:5001/api/docking/scout \
  -H 'Content-Type: application/json' \
  -d '{"receptor_name": "CDK2", "ligand_name": "staurosporine"}'
```
Returns `pocket_center`, `box_size`, `n_torsions`, `expected_score_range` from PDB+ChEMBL.

### Run a docking campaign
```bash
curl -X POST http://localhost:5001/api/docking/campaign/start \
  -H 'Content-Type: application/json' \
  -d '{
    "graph_id": "YOUR_ZEP_UUID",
    "n_workers": 4,
    "jobs": [
      {
        "job_id": "CDK2_staurosporine",
        "receptor_path": "/data/cdk2_receptor.pdbqt",
        "ligand_path":   "/data/staurosporine.sdf",
        "receptor_name": "CDK2",
        "ligand_name":   "staurosporine",
        "n_torsions": 5
      }
    ]
  }'
```

### Poll progress
```bash
curl http://localhost:5001/api/docking/campaign/{campaign_id}
```

### Build drug discovery simulation from results
```bash
curl -X POST http://localhost:5001/api/docking/discovery/prepare \
  -H 'Content-Type: application/json' \
  -d '{
    "project_name": "CDK2 inhibitor screen",
    "disease_context": "CDK2 is overexpressed in 80% of breast cancers.",
    "competing_compounds": ["palbociclib", "ribociclib"],
    "records": [{ "job_id": "...", "receptor_name": "CDK2", ... }]
  }'
```
Returns `project_id` + `graph_id` ready for the existing MiroFish simulation pipeline.

## How guidance works

```
receptor_name + ligand_name
        ↓
    WebScout
   /         \
PDB found   ChEMBL found
     ↓              ↓
crystal centroid  pChEMBL → ΔG
= pocket_center   = expected score range
= box_size
= n_torsions
= Hopfield seed
        ↓
   GuidedDocking
        ↓
   GEOCK engine.dock()
   (faster, more accurate)
        ↓
   validate vs ChEMBL
        ↓
   ZepDockingWriter → Zep graph
        ↓
   MiroFish ReportAgent
```

## Guidance modes

| Mode | Scout found | Effect |
|---|---|---|
| `fully_guided` | Crystal + affinity | Exact pocket + score validation |
| `pocket_guided` | Crystal only | Exact pocket, no score validation |
| `score_guided` | Affinity only | Full search, result validated |
| `unguided` | Nothing | Full search, no changes |

## Testing

```bash
python3 test_bridge.py        # 72 unit tests, no network needed
python3 test_integration.py   # real PDB compounds, needs internet
```

## Known PDB compound codes for testing

| Compound | PDB code | Target | Known ΔG |
|---|---|---|---|
| ATP | ATP | CDK2 | — |
| Staurosporine | STU | CDK2/PKC | ~-10.9 kcal/mol |
| Imatinib (Gleevec) | STI | ABL1 kinase | ~-13.6 kcal/mol |
| Dasatinib | 1N1 | ABL1/SRC | ~-13.6 kcal/mol |
| Erlotinib | AQ4 | EGFR | ~-11.0 kcal/mol |
| Vemurafenib | 032 | BRAF V600E | ~-12.3 kcal/mol |
