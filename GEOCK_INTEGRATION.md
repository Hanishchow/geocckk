# GEOCK + MiroFish Integration Guide

## What was built

Three backend services + one Flask blueprint added to MiroFish.
Zero changes to any existing MiroFish file except:
- `backend/app/__init__.py` — registers the new blueprint  
- `backend/app/api/__init__.py` — imports the new module  
- `backend/app/config.py` — adds `GEOCK_WEIGHTS_DIR` config key  
- `.env.example` — documents the new env var  

---

## New files

```
backend/app/services/geock_bridge/
    __init__.py              — exports all public classes
    zep_docking_writer.py    — converts GEOCK results → Zep knowledge graph
    campaign_runner.py       — parallel docking campaigns (ThreadPoolExecutor)
    discovery_simulation.py  — builds MiroFish project from docking results

backend/app/api/
    docking.py               — Flask routes at /api/docking/*
```

---

## Setup

### 1. Add to `.env`
```
GEOCK_WEIGHTS_DIR=geock/weights/
```

### 2. Install GEOCK alongside MiroFish
```bash
cd /path/to/geock_mc
maturin develop --release          # compile Rust engine

cd /path/to/geock
pip install -e .                   # install GEOCK as a package
```

### 3. Pre-train GEOCK (one-time, ~4h on CPU)
```bash
python -m geock.pretrain.pretrain \
    --pdbind_dir /data/PDBbind2020_general \
    --output_dir geock/weights/ \
    --max_complexes 3000
```
If you skip pre-training, the engine still works with untrained weights
(worse docking quality but full pipeline runs).

---

## Usage patterns

### Pattern A — Direct API: single docking result → Zep graph

```python
# After running engine.dock() in GEOCK:
from app.services.geock_bridge import ZepDockingWriter, DockingRecord

writer = ZepDockingWriter()
graph_id = writer.create_graph("CDK2 campaign")    # creates Zep graph

# Convert GEOCK result to bridge record
rec = ZepDockingWriter.from_geock_result(
    job_id        = "1ATP",
    receptor_path = "1atp_receptor.pdbqt",
    ligand_path   = "1atp_ligand.sdf",
    dock_result   = result,   # geock.engine.DockingResult
)
writer.write_record(graph_id, rec)

# graph_id can now be used in MiroFish's existing report pipeline
```

### Pattern B — HTTP API: parallel docking campaign

```bash
# 1. Create Zep graph first (via existing MiroFish /api/graph/* endpoints)

# 2. Start campaign
curl -X POST http://localhost:5001/api/docking/campaign/start \
  -H 'Content-Type: application/json' \
  -d '{
    "graph_id": "your-zep-uuid",
    "n_workers": 4,
    "jobs": [
      {"job_id":"1ATP","receptor_path":"/data/1atp_rec.pdbqt","ligand_path":"/data/1atp_lig.sdf","n_torsions":5},
      {"job_id":"2XYZ","receptor_path":"/data/2xyz_rec.pdbqt","ligand_path":"/data/2xyz_lig.sdf","n_torsions":3}
    ]
  }'
# Returns: {"success":true,"campaign_id":"campaign_abc123","n_jobs":2}

# 3. Poll progress
curl http://localhost:5001/api/docking/campaign/campaign_abc123
# Returns: {"success":true,"data":{"status":"running","n_completed":1,"progress_pct":50.0,...}}

# 4. Stop early if needed
curl -X POST http://localhost:5001/api/docking/campaign/campaign_abc123/stop
```

### Pattern C — Full drug discovery simulation

```bash
# One call builds the Zep graph AND creates a MiroFish project
curl -X POST http://localhost:5001/api/docking/discovery/prepare \
  -H 'Content-Type: application/json' \
  -d '{
    "project_name": "CDK2 inhibitor screen",
    "disease_context": "CDK2 is overexpressed in 80% of breast cancers. Current approved inhibitors have significant toxicity.",
    "competing_compounds": ["palbociclib", "ribociclib", "abemaciclib"],
    "regulatory_context": "FDA has granted Fast Track designation to two CDK2 inhibitors.",
    "n_agents": 30,
    "n_rounds": 20,
    "records": [
      {
        "job_id": "compound_1",
        "receptor_name": "CDK2",
        "ligand_name": "compound_1",
        "pocket_center": [12.5, -3.2, 8.1],
        "box_size": [20, 20, 20],
        "n_torsions": 5,
        "best_score": -9.4,
        "best_vina": -8.8,
        "runtime_s": 12.3,
        "top_poses": [
          {"rank":1,"vina_score":-8.8,"ensemble_score":-9.4,"hopfield_bonus":0.3,"translation":[12.5,-3.2,8.1],"n_torsions":5}
        ]
      }
    ]
  }'

# Returns:
# {
#   "success": true,
#   "project_id": "proj_abc123",
#   "graph_id": "zep-uuid",
#   "simulation_requirement": "预测任务: ...",
#   "report_requirement": "基于 compound_1 ...",
#   "next_step": "POST /api/simulation/create with project_id=proj_abc123 graph_id=zep-uuid"
# }

# Then use the existing MiroFish endpoints:
# POST /api/simulation/create    { project_id, graph_id }
# POST /api/simulation/prepare   { simulation_id }
# POST /api/simulation/start     { simulation_id }
# POST /api/report/generate      { simulation_id, requirement: rep_req }
```

---

## What happens inside each pattern

**Pattern A/B** (Zep graph only):
```
GEOCK results → DockingRecord → build_episodes() → natural-language sentences
→ GraphBuilderService.build_graph_async() → Zep extracts entities/edges
→ graph_id ready for ZepToolsService / ReportAgent
```

**Pattern C** (full simulation):
```
GEOCK results + context → build_seed_text() → 2000-char seed document
→ GraphBuilderService → Zep graph (Compound/Protein/PharmaCo nodes)
→ ProjectManager.create_project() → MiroFish project created
→ /api/simulation/prepare → OasisProfileGenerator creates pharma stakeholder agents
   (Researcher, Medicinal Chemist, FDA Reviewer, Investor, Competing Lab)
→ /api/simulation/start → OASIS runs Twitter+Reddit simulation
   (agents debate: "Is this compound worth developing?")
→ /api/report/generate → ReportAgent queries Zep, interviews agents,
   generates prediction report: clinical likelihood, timeline, risks, market
```

---

## What the MiroFish OASIS simulation actually predicts

Given compound X docks to protein Y with score Z:

- **Researcher agents**: "Is this score believable? What's the selectivity?"
- **Pharma agents**: "What's the ADMET profile? Can we get IP protection?"
- **Regulatory agents**: "What predications are needed before IND filing?"
- **Investor agents**: "How large is the market? Who are the competitors?"
- **Competing lab agents**: "We have a better compound in Phase II already."

The ReportAgent reads their interactions and produces:
- Probability of advancing to clinical trials (based on swarm consensus)
- Predicted development timeline
- Key risks flagged by regulatory/competitive agents
- Market size estimate from investor agent reasoning

This is **legitimate social simulation** — not using OASIS as a compute scheduler,
but simulating how the real stakeholder community would react to the discovery.

---

## API endpoints reference

| Method | Path | Description |
|--------|------|-------------|
| GET    | /api/docking/health | Check if GEOCK is importable |
| POST   | /api/docking/campaign/start | Start parallel docking campaign |
| GET    | /api/docking/campaign/{id} | Poll campaign state |
| POST   | /api/docking/campaign/{id}/stop | Stop campaign |
| POST   | /api/docking/graph/write | Write one DockingRecord to Zep |
| POST   | /api/docking/discovery/prepare | Full project setup from docking |

---

## What was deliberately NOT done

- **OASIS agents do not run GEOCK** — docking is computational, not social.
  The campaign runner uses `ThreadPoolExecutor`, not OASIS.
- **GEOCK does not call MiroFish during docking** — GEOCK remains a standalone engine.
  Results flow into MiroFish AFTER docking completes.
- **No invented benchmark numbers** — the simulation predicts community reaction,
  not molecular properties. Molecular scores come only from GEOCK's real pipeline.
