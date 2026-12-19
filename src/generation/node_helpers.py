"""Small shared helpers used by generation graph nodes."""

from generation.state import CVPipelineState


def resolve_max_pages(state: CVPipelineState) -> int:
    """Resolve target pages from typed strategy metadata or its human-readable description."""
    strategy_meta = state.get("strategy_metadata")
    if strategy_meta and hasattr(strategy_meta, "max_pages"):
        return int(strategy_meta.max_pages)

    strategy_text = state.get("strategy_info", "").lower()
    if "3 pages" in strategy_text or "3-page" in strategy_text:
        return 3
    if "1 page" in strategy_text or "1-page" in strategy_text:
        return 1
    return 2
