"""Legacy compat entrypoint for the CV generation pipeline.

Delegates entirely to the new, modular 'generation' package.
"""

from generation.analysis_nodes import node_job_analyzer, node_requirement_extractor
from generation.graph import build_graph
from generation.helpers import (
    compress_experience_llm as _compress_experience_llm,
    generate_skill_bridging_map as _generate_skill_bridging_map,
    llm_text as _llm_text,
    prune_recent_experience as _prune_recent_experience,
    robust_json_loads,
    score_by_keywords as _score_by_keywords,
)
from generation.nodes import (
    node_auditor,
    node_drafter,
    node_refiner,
    node_retriever,
)
from generation.state import CVPipelineState
from generation.strategy_selection import node_strategy_selector

__all__ = [
    "CVPipelineState",
    "build_graph",
    "node_job_analyzer",
    "node_requirement_extractor",
    "node_strategy_selector",
    "node_retriever",
    "node_drafter",
    "node_refiner",
    "node_auditor",
    "_llm_text",
    "robust_json_loads",
    "_score_by_keywords",
    "_generate_skill_bridging_map",
    "_compress_experience_llm",
    "_prune_recent_experience",
]
