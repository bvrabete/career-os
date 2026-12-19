"""Small shared helpers used by generation graph nodes."""

from pathlib import Path
import re

import kb_config
from generation.grouping import (
    _detect_employment_type,
    _extract_start_date_normalized,
    _get_org_slug,
    _is_parallel_startup_track,
    resolve_timeline_conflicts,
)
from generation.pruning import (
    _deduplicate_scored_experiences,
    _get_wiki_dir,
    calculate_experience_weight,
)
from generation.retrieval import _parse_yaml_frontmatter_from_text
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


def retrieve_raw_experiences(
    wiki_dir: Path | None = None,
    org_culture: str = "corporate",
    parallel_venture_policy: str = "strict_single_timeline",
) -> tuple[list[str], list[str]]:
    """Load all canonical experience entries with timeline resolution and zero bullet-dropping or LLM compression."""
    base_dir = wiki_dir if wiki_dir is not None else _get_wiki_dir()
    experiences_dir = base_dir / "wiki" / "experiences"
    if not experiences_dir.exists():
        return [], []

    loaded: list[tuple[int, str, str, str]] = []
    for entry_path in sorted(experiences_dir.glob("*.md")):
        content = entry_path.read_text(encoding="utf-8")
        if len(content) < 50:
            continue
        loaded.append((50, entry_path.name, content, "Raw canonical wiki record"))

    def _calc_weight(item: tuple[int, str, str, str]) -> float:
        s, _, c, _ = item
        item_fm = _parse_yaml_frontmatter_from_text(c)
        emp_t = _detect_employment_type(item_fm, c)
        return calculate_experience_weight(s, item_fm, employment_type=emp_t, org_culture=org_culture)

    loaded.sort(key=_calc_weight, reverse=True)
    deduplicated = _deduplicate_scored_experiences(loaded)
    scoring_cfg = kb_config.get_scoring_config()
    min_contract_score = int(scoring_cfg.get("MIN_CONCURRENT_CONTRACT_SCORE", 25))
    effective_policy = "highlight_entrepreneurial" if org_culture == "startup" else parallel_venture_policy
    deduplicated = resolve_timeline_conflicts(
        deduplicated,
        parallel_venture_policy=effective_policy,
        min_contract_score=min_contract_score,
    )
    deduplicated.sort(
        key=lambda item: _extract_start_date_normalized(_parse_yaml_frontmatter_from_text(item[2])),
        reverse=True,
    )

    entries: list[str] = []
    slugs: list[str] = []
    for _, name, content, justification in deduplicated:
        slug = name.replace(".md", "")
        slugs.append(slug)
        fm = _parse_yaml_frontmatter_from_text(content)
        emp_type = _detect_employment_type(fm, content)
        is_startup = _is_parallel_startup_track(fm)
        start_date_str = _extract_start_date_normalized(fm)
        org_slug = _get_org_slug(name, fm)
        if org_slug and org_slug not in slugs:
            slugs.append(org_slug)
        clean_content = re.sub(r"<!--.*?-->", "", content, flags=re.DOTALL).strip()
        wrapped = (
            f"--- CAREER ENTRY: {name} | START_DATE: {start_date_str} | "
            f"EMPLOYMENT_TYPE: {emp_type} | IS_STARTUP_TRACK: {is_startup} | "
            f"(SEMANTIC RELEVANCE SCORE: 50) ---\n"
            f"JUSTIFICATION: {justification}\n"
            f"{clean_content}\n"
            f"--- END CAREER ENTRY ---\n"
        )
        entries.append(wrapped)

    return entries, slugs
