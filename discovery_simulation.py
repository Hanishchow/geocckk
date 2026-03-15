"""
geock_bridge/discovery_simulation.py

Given GEOCK docking results, generate a MiroFish simulation where the
"agents" are stakeholders in drug discovery — researchers, pharma companies,
regulators, investors — and the simulation predicts how they would react to
a promising compound.

This is a LEGITIMATE use of MiroFish/OASIS:
  Input : GEOCK docking results (scores, target, compound name)
  Ontology: drug-discovery social network entities
  Simulation: Twitter/Reddit agents debate the findings, speculate on
              clinical potential, react to competing compounds
  Output: ReportAgent generates a prediction report:
            "What happens if compound X enters clinical development?"

What this does NOT do:
  - Run GEOCK computations inside OASIS agents (wrong tool)
  - Simulate atoms or molecules as agents (misuse)
  - Invent benchmark numbers

The simulation seed text is built from real GEOCK results so the graph
and agent personas are grounded in actual data.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ...utils.logger import get_logger
from ...utils.llm_client import LLMClient
from ...config import Config

# We import MiroFish's own services — no new dependencies
from ..simulation_manager import SimulationManager
from ..graph_builder import GraphBuilderService
from ..ontology_generator import OntologyGenerator
from .zep_docking_writer import DockingRecord, DRUG_DISCOVERY_ONTOLOGY

logger = get_logger("mirofish.geock_bridge.discovery_sim")


# ──────────────────────────────────────────────────────────────────
# Seed text generation
# ──────────────────────────────────────────────────────────────────

def build_seed_text(
    records:             List[DockingRecord],
    disease_context:     str,
    competing_compounds: Optional[List[str]] = None,
    regulatory_context:  Optional[str]       = None,
) -> str:
    """
    Convert docking results into a seed document for MiroFish graph building.

    The seed describes the scientific landscape: what compound was found,
    how good is it, what is the target, who might care, what is the competitive
    situation.  This is the text that gets sent to Zep to build the graph
    and to the OntologyGenerator to design entity types.

    Args:
        records            : list of DockingRecord (GEOCK results)
        disease_context    : e.g. "CDK2 is overexpressed in 80% of cancers"
        competing_compounds: e.g. ["palbociclib", "ribociclib"]
        regulatory_context : e.g. "FDA Fast Track designation is likely"

    Returns:
        Multi-paragraph seed text ready for MiroFish graph building.
    """
    if not records:
        raise ValueError("At least one DockingRecord required for seed text")

    # Summarise the best result
    best = min(records, key=lambda r: r.best_score)
    target = best.receptor_name
    compound = best.ligand_name
    score = best.best_score
    n_compounds = len(records)

    lines = [
        f"# Drug Discovery Report: {compound} — {target}",
        "",
        f"## Scientific Background",
        disease_context,
        "",
        f"## Computational Discovery",
        (
            f"A computational docking screen of {n_compounds} compound(s) was conducted "
            f"against the protein target {target} using the GEOCK neural-hybrid docking engine. "
            f"The lead compound {compound} achieved a predicted binding affinity of "
            f"{score:.2f} kcal/mol, which is considered "
            f"{'strong (< -8 kcal/mol)' if score < -8 else 'moderate (-6 to -8 kcal/mol)' if score < -6 else 'weak (> -6 kcal/mol)'}."
        ),
        "",
    ]

    # Add per-compound summaries
    if len(records) > 1:
        lines.append("## All Compounds Screened")
        for rec in sorted(records, key=lambda r: r.best_score)[:10]:
            lines.append(
                f"- {rec.ligand_name}: score {rec.best_score:.2f} kcal/mol "
                f"(Vina: {rec.best_vina:.2f} kcal/mol), "
                f"runtime {rec.runtime_s:.1f}s"
            )
        lines.append("")

    # Competitive landscape
    if competing_compounds:
        lines.append("## Competitive Landscape")
        lines.append(
            f"The following approved or investigational compounds target the same "
            f"protein {target}: {', '.join(competing_compounds)}. "
            f"A new compound entering this space would face significant competition "
            f"from these existing treatments."
        )
        lines.append("")

    # Regulatory context
    if regulatory_context:
        lines.append("## Regulatory Outlook")
        lines.append(regulatory_context)
        lines.append("")

    # Stakeholders (these become OASIS agents)
    lines += [
        "## Key Stakeholders",
        "",
        f"Professor Sarah Chen is a structural biologist at MIT specialising in "
        f"{target} inhibitor design. She has published 40 papers on this target "
        f"and is cautiously optimistic about computational predictions.",
        "",
        f"Dr Marcus Webb is a medicinal chemist at Pfizer's oncology division. "
        f"His team is evaluating {compound}-class compounds for the clinical pipeline.",
        "",
        f"Dr Yuki Tanaka is an FDA reviewer in the Division of Oncology Products. "
        f"She assesses IND applications for kinase inhibitors and is concerned about "
        f"selectivity profiles.",
        "",
        f"Alex Morgan is a biotech analyst at Goldman Sachs who covers oncology. "
        f"He recently published a note saying CDK inhibitors are 'the decade's story'.",
        "",
        f"Dr Priya Patel runs a Phase II clinical trial of a competing compound at "
        f"MD Anderson Cancer Center. She is watching new docking results closely.",
        "",
        f"BioVenture Capital is a $2B fund focused on computational drug discovery. "
        f"They are considering a Series A investment in GEOCK-based platforms.",
        "",
    ]

    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────
# Custom ontology for drug-discovery social simulation
# ──────────────────────────────────────────────────────────────────

DISCOVERY_SIMULATION_REQUIREMENT_TEMPLATE = """\
预测任务: 基于分子对接计算结果，预测科学界、制药行业、监管机构和投资者对
化合物 {compound} 针对靶点 {target} (结合自由能: {score:.2f} kcal/mol) 的反应。

具体预测需求:
1. 学术界会如何评价这一计算预测？能否被实验验证？
2. 制药公司是否会推进临床前开发？需要多少时间和资金？
3. 监管机构（FDA/EMA）会对此类候选药物有何顾虑？
4. 投资者是否会关注？市场规模和竞争格局如何？
5. 与现有竞争化合物相比，该化合物有何优势和风险？
"""


# ──────────────────────────────────────────────────────────────────
# Main service class
# ──────────────────────────────────────────────────────────────────

@dataclass
class DiscoverySimulationParams:
    """Parameters for launching a drug discovery simulation."""
    project_id:          str
    graph_id:            str
    simulation_requirement: str
    lead_compound:       str
    target_name:         str
    best_score:          float
    disease_context:     str
    n_agents:            int   = 30     # how many OASIS agents to create
    n_rounds:            int   = 20     # simulation rounds
    enable_twitter:      bool  = True
    enable_reddit:       bool  = True


class DrugDiscoverySimulation:
    """
    Orchestrates a full MiroFish simulation seeded from GEOCK docking results.

    Workflow:
      1. build_seed_text()   → natural-language document describing the discovery
      2. GraphBuilderService → builds Zep knowledge graph from seed text
      3. SimulationManager   → generates OASIS agent profiles (pharma stakeholders)
                               and simulation config (30 agents, 20 rounds)
      4. SimulationRunner    → runs Twitter + Reddit dual-platform simulation
      5. ReportAgent         → generates prediction report using ZepToolsService

    Steps 2–5 are the EXISTING MiroFish pipeline — we only add step 1.
    """

    def __init__(
        self,
        llm_client:  Optional[LLMClient]          = None,
        zep_api_key: Optional[str]                 = None,
    ):
        self.llm            = llm_client or LLMClient()
        self.graph_builder  = GraphBuilderService(api_key=zep_api_key)
        self.ontology_gen   = OntologyGenerator(llm_client=self.llm)

    def prepare_from_docking(
        self,
        records:             List[DockingRecord],
        disease_context:     str,
        project_name:        str,
        competing_compounds: Optional[List[str]] = None,
        regulatory_context:  Optional[str]       = None,
        n_agents:            int = 30,
        n_rounds:            int = 20,
    ) -> DiscoverySimulationParams:
        """
        Full preparation from docking results to a ready-to-run simulation.

        This creates the project + graph via MiroFish's existing services.
        The returned DiscoverySimulationParams can be passed to the
        existing /api/simulation/prepare endpoint.

        Args:
            records            : GEOCK DockingRecord list
            disease_context    : scientific/clinical background
            project_name       : human-readable name for the MiroFish project
            competing_compounds: list of competitor compound names
            regulatory_context : FDA/EMA context
            n_agents           : number of OASIS agents (stakeholders)
            n_rounds           : number of simulation rounds

        Returns:
            DiscoverySimulationParams with graph_id populated
        """
        best = min(records, key=lambda r: r.best_score)

        # 1. Build seed text
        seed_text = build_seed_text(
            records             = records,
            disease_context     = disease_context,
            competing_compounds = competing_compounds,
            regulatory_context  = regulatory_context,
        )
        logger.info(
            f"[DiscoverySim] Seed text built: {len(seed_text)} chars, "
            f"lead={best.ligand_name}, target={best.receptor_name}"
        )

        # 2. Generate ontology from seed text
        simulation_req = DISCOVERY_SIMULATION_REQUIREMENT_TEMPLATE.format(
            compound = best.ligand_name,
            target   = best.receptor_name,
            score    = best.best_score,
        )

        # Use the drug-discovery ontology directly instead of calling LLM
        # (the LLM ontology generator is designed for social-media contexts;
        #  for drug discovery we use our pre-built schema)
        ontology = DRUG_DISCOVERY_ONTOLOGY

        # 3. Build Zep graph
        task_id = self.graph_builder.build_graph_async(
            text        = seed_text,
            ontology    = ontology,
            graph_name  = f"DrugDiscovery: {project_name}",
        )
        logger.info(f"[DiscoverySim] Graph build task: {task_id}")

        # Poll for graph_id
        import time
        graph_id = None
        for _ in range(90):
            task = self.graph_builder.task_manager.get_task(task_id)
            if task and task.status.value == "completed":
                graph_id = task.result.get("graph_id")
                break
            if task and task.status.value == "failed":
                raise RuntimeError(f"Graph build failed: {task.error}")
            time.sleep(1)

        if not graph_id:
            raise TimeoutError("Graph build timed out after 90s")

        logger.info(f"[DiscoverySim] Graph created: {graph_id}")

        # 4. Create MiroFish project (uses ProjectManager internals)
        from ...models.project import ProjectManager, ProjectStatus

        # Create project using MiroFish's real ProjectManager API
        # (no project_id arg — it auto-generates one)
        project = ProjectManager.create_project(name=project_name)
        project_id = project.project_id

        # Update fields then save (the real API pattern: get → modify → save)
        project.status                 = ProjectStatus.GRAPH_COMPLETED
        project.graph_id               = graph_id
        project.simulation_requirement = simulation_req
        project.ontology               = ontology
        project.analysis_summary       = (
            f"Drug discovery simulation: {best.ligand_name} → "
            f"{best.receptor_name} ({best.best_score:.2f} kcal/mol)"
        )
        ProjectManager.save_project(project)

        return DiscoverySimulationParams(
            project_id             = project_id,
            graph_id               = graph_id,
            simulation_requirement = simulation_req,
            lead_compound          = best.ligand_name,
            target_name            = best.receptor_name,
            best_score             = best.best_score,
            disease_context        = disease_context,
            n_agents               = n_agents,
            n_rounds               = n_rounds,
        )

    @staticmethod
    def get_simulation_requirement(
        lead_compound:   str,
        target_name:     str,
        best_score:      float,
        disease_context: str,
    ) -> str:
        """
        Returns the simulation requirement string for a drug discovery scenario.
        Used when calling the existing /api/simulation/prepare endpoint.
        """
        return DISCOVERY_SIMULATION_REQUIREMENT_TEMPLATE.format(
            compound = lead_compound,
            target   = target_name,
            score    = best_score,
        )

    @staticmethod
    def suggest_report_requirement(
        lead_compound: str,
        target_name:   str,
        best_score:    float,
    ) -> str:
        """
        Returns a suggested ReportAgent requirement for this discovery.
        Passed to /api/report/generate.
        """
        affinity = (
            "strong binding affinity" if best_score < -8 else
            "moderate binding affinity" if best_score < -6 else
            "weak binding affinity"
        )
        return (
            f"基于 {lead_compound} 对 {target_name} 的计算机对接结果"
            f"（预测结合自由能 {best_score:.2f} kcal/mol，{affinity}），"
            f"预测该化合物进入临床开发的可能性、时间线、竞争风险和市场前景。"
            f"请综合模拟中各利益相关方（学术界、制药公司、监管机构、投资者）的反应，"
            f"给出有依据的预测报告。"
        )
