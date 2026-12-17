"""LangGraph orchestration and compilation for the CV generation pipeline."""

from typing import Any
from langgraph.graph import END, StateGraph
from langgraph.types import RetryPolicy

from generation.state import CVPipelineState
from generation.nodes import (
    node_analyzer,
    node_retriever,
    node_drafter,
    node_refiner,
    node_compressor,
    node_auditor,
)
from generation.evidence_nodes import node_evidence_validator
from generation.selection_nodes import (
    node_requirement_mapper,
    node_evidence_selector,
)
from kb_config import get_coverage_selection_enabled


def build_graph() -> Any:
    """Build, configure, and compile the CV generation LangGraph pipeline."""
    workflow = StateGraph(CVPipelineState)

    # Retry policy for transient LLM errors
    llm_retry = RetryPolicy(max_attempts=3)

    # Register nodes
    workflow.add_node("analyzer", node_analyzer, retry_policy=llm_retry)
    workflow.add_node("retriever", node_retriever, retry_policy=llm_retry)
    workflow.add_node("drafter", node_drafter, retry_policy=llm_retry)
    workflow.add_node("refiner", node_refiner)  # refiner handles its own Command routing
    workflow.add_node("compressor", node_compressor, retry_policy=llm_retry)
    workflow.add_node("evidence_validator", node_evidence_validator)
    workflow.add_node("auditor", node_auditor, retry_policy=llm_retry)

    enable_selection = get_coverage_selection_enabled()
    if not enable_selection:
        raise ValueError("GENERATION.ENABLE_COVERAGE_SELECTION must be true for evidence-validated CV export.")
    workflow.add_node("requirement_mapper", node_requirement_mapper, retry_policy=llm_retry)
    workflow.add_node("evidence_selector", node_evidence_selector)

    # Establish linear transitions
    workflow.set_entry_point("analyzer")
    workflow.add_edge("analyzer", "retriever")

    workflow.add_edge("retriever", "requirement_mapper")
    workflow.add_edge("requirement_mapper", "evidence_selector")
    workflow.add_edge("evidence_selector", "drafter")

    workflow.add_edge("drafter", "refiner")

    # Refiner routes over-budget drafts through compression before provenance validation.
    # When compressor finishes, it loops back to refiner
    workflow.add_edge("compressor", "refiner")

    workflow.add_edge("evidence_validator", "auditor")
    workflow.add_edge("auditor", END)

    return workflow.compile()
