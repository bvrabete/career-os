"""LangGraph orchestration and compilation for the CV generation pipeline."""

from typing import Any
from langgraph.graph import StateGraph

from generation.analysis_nodes import node_job_analyzer, node_requirement_extractor
from generation.evidence_nodes import node_evidence_validator
from generation.nodes import (
    node_auditor,
    node_compressor,
    node_drafter,
    node_refiner,
    node_retriever,
    node_reviser,
)
from generation.selection_nodes import (
    node_evidence_selector,
    node_requirement_mapper,
)
from generation.state import CVPipelineState
from generation.strategy_selection import node_strategy_selector
from kb_config import get_coverage_selection_enabled


def build_graph() -> Any:
    """Build, configure, and compile the CV generation LangGraph pipeline."""
    workflow = StateGraph(CVPipelineState)

    # Register Stage 1 single-responsibility nodes (1A -> 1B -> 1C)
    workflow.add_node("job_analyzer", node_job_analyzer)
    workflow.add_node("requirement_extractor", node_requirement_extractor)
    workflow.add_node("strategy_selector", node_strategy_selector)

    # Register downstream retrieval, selection, drafting, validation, and review nodes
    workflow.add_node("retriever", node_retriever)
    workflow.add_node("drafter", node_drafter)
    workflow.add_node("reviser", node_reviser)
    workflow.add_node("refiner", node_refiner)  # refiner handles its own Command routing
    workflow.add_node("compressor", node_compressor)
    workflow.add_node("evidence_validator", node_evidence_validator)
    workflow.add_node("auditor", node_auditor)

    enable_selection = get_coverage_selection_enabled()
    if not enable_selection:
        raise ValueError("GENERATION.ENABLE_COVERAGE_SELECTION must be true for evidence-validated CV export.")
    workflow.add_node("requirement_mapper", node_requirement_mapper)
    workflow.add_node("evidence_selector", node_evidence_selector)

    # Stage 1 linear flow: 1A -> 1B -> 1C -> Retrieval (Gate 1 enforced at retriever entry)
    workflow.set_entry_point("job_analyzer")
    workflow.add_edge("job_analyzer", "requirement_extractor")
    workflow.add_edge("requirement_extractor", "strategy_selector")
    workflow.add_edge("strategy_selector", "retriever")

    workflow.add_edge("retriever", "requirement_mapper")
    workflow.add_edge("requirement_mapper", "evidence_selector")
    workflow.add_edge("evidence_selector", "drafter")

    workflow.add_edge("drafter", "refiner")
    workflow.add_edge("compressor", "refiner")
    workflow.add_edge("evidence_validator", "auditor")
    workflow.add_edge("reviser", "refiner")

    return workflow.compile()
