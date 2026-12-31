"""Strict YAML frontmatter loaders, body conflict checks, and directive builders for Stage 1 Step 3."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, cast

from generation.state import RegionalStrategy, TrackStrategy
from generation.strategy import _parse_yaml_frontmatter
from schemas.analysis_models import JobAnalysis
from schemas.strategy_models import (
    ConcurrentRolePolicy,
    DirectiveOrigin,
    PageLimitMode,
    StrategyDirectives,
    TimelinePolicyStatus,
)
from utils import validate_path

_CANONICAL_STREAMS = frozenset(
    {"professional_ic", "people_management", "executive", "operations_support"}
)
_VALID_PAGE_LIMIT_MODES = frozenset({"preferred", "hard"})
_VALID_CONCURRENT_POLICIES = frozenset({"primary_focus", "highlight_ventures"})

_FRONTMATTER_RE = re.compile(r"^---\n.*?\n---\s*\n?", re.DOTALL)
_STRICT_PAGE_PROSE_RE = re.compile(r"\bstrictly\b[^\n]*\bpage", re.IGNORECASE)
_PHONE_RE = re.compile(r"\+\d[\d\s\-()]{6,}\d")
_RELOCATION_HEADER_RE = re.compile(
    r"(?:^##\s*relocation\b|\[target area\]|\bbased in\b[^\n]*\brelocat)",
    re.IGNORECASE | re.MULTILINE,
)

_DEFERRED_UNRESOLVED_NOTE = (
    "Concurrent-role presentation policy is unresolved until a career track is selected."
)
_ADR0012_DATES_PRESERVED_NOTE = (
    "Source-backed start/end dates are never clamped, and active retrieval loads all canonical roles "
    "losslessly without pre-matching omission (legacy pruning._consolidate_company_roles is unused in active "
    "retrieval); manifest-recorded concurrent-role omission accounting is deferred to Stage 2 (evidence_selector)."
)


@dataclass(frozen=True)
class ValidatedLocationStrategy:
    """Validated location strategy loaded strictly from YAML frontmatter."""

    slug: str
    path: Path
    raw_text: str
    body_markdown: str
    frontmatter: dict[str, Any]
    regions: list[str]
    aliases: list[str]
    is_fallback: bool
    max_pages: int
    page_limit_mode: PageLimitMode
    section_order: list[str]
    pdf_template: str


@dataclass(frozen=True)
class ValidatedTrackStrategy:
    """Validated career-track strategy loaded strictly from YAML frontmatter."""

    slug: str
    path: Path
    raw_text: str
    body_markdown: str
    frontmatter: dict[str, Any]
    title: str
    archetype: str
    focus: list[str]
    career_stream: str
    career_levels: list[str]
    seniority_levels: list[str]
    org_culture: str
    concurrent_role_policy: ConcurrentRolePolicy


def _extract_body_markdown(raw_text: str) -> str:
    return _FRONTMATTER_RE.sub("", raw_text, count=1).strip()


def _as_non_empty_str_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    return [str(item).strip() for item in raw if item is not None and str(item).strip()]


def _migration_hint(wiki_dir: Path, file_path: Path, missing: list[str]) -> str:
    keys = ", ".join(missing)
    return (
        f"Strategy file '{file_path}' is missing required YAML frontmatter key(s): {keys}. "
        f"Run `uv run kb-fix --wiki-dir {wiki_dir} --dry-run` to inspect and migrate strategy files."
    )


def _validate_location_frontmatter(
    wiki_dir: Path, path: Path, fm: dict[str, Any]
) -> ValidatedLocationStrategy:
    missing: list[str] = []
    regions = _as_non_empty_str_list(fm.get("regions"))
    aliases = _as_non_empty_str_list(fm.get("aliases"))
    is_fallback = fm.get("is_fallback")
    max_pages_raw = fm.get("max_pages")
    max_pages = (
        max_pages_raw
        if not isinstance(max_pages_raw, bool) and isinstance(max_pages_raw, int) and max_pages_raw > 0
        else None
    )
    page_limit_mode_raw = str(fm.get("page_limit_mode") or "").strip().lower()
    section_order = _as_non_empty_str_list(fm.get("section_order"))
    pdf_template = str(fm.get("pdf_template") or "").strip()

    if not regions:
        missing.append("regions")
    if not aliases:
        missing.append("aliases")
    if not isinstance(is_fallback, bool):
        missing.append("is_fallback (boolean)")
    if max_pages is None:
        missing.append("max_pages (positive integer)")
    if page_limit_mode_raw not in _VALID_PAGE_LIMIT_MODES:
        missing.append("page_limit_mode ('preferred' | 'hard')")
    if not section_order:
        missing.append("section_order (list)")
    if not pdf_template:
        missing.append("pdf_template")
    if missing or max_pages is None:
        raise ValueError(_migration_hint(wiki_dir, path, missing))

    raw_text = path.read_text(encoding="utf-8")
    slug = path.stem.replace("strategy-", "").lower()
    return ValidatedLocationStrategy(
        slug=slug,
        path=path,
        raw_text=raw_text,
        body_markdown=_extract_body_markdown(raw_text),
        frontmatter=fm,
        regions=regions,
        aliases=aliases,
        is_fallback=bool(is_fallback),
        max_pages=max_pages,
        page_limit_mode=cast(PageLimitMode, page_limit_mode_raw),
        section_order=section_order,
        pdf_template=pdf_template,
    )


def _validate_track_frontmatter(
    wiki_dir: Path, path: Path, fm: dict[str, Any]
) -> ValidatedTrackStrategy:
    missing: list[str] = []
    career_stream = str(fm.get("career_stream") or "").strip().lower()
    career_levels = [lv.lower() for lv in _as_non_empty_str_list(fm.get("career_levels"))]
    org_culture = str(fm.get("org_culture") or "").strip().lower()
    concurrent_raw = str(fm.get("concurrent_role_policy") or "").strip().lower()

    if career_stream not in _CANONICAL_STREAMS:
        missing.append("career_stream")
    if not career_levels:
        missing.append("career_levels")
    if not org_culture:
        missing.append("org_culture")
    if concurrent_raw not in _VALID_CONCURRENT_POLICIES:
        missing.append("concurrent_role_policy ('primary_focus' | 'highlight_ventures')")
    if missing:
        raise ValueError(_migration_hint(wiki_dir, path, missing))

    raw_text = path.read_text(encoding="utf-8")
    slug = path.stem.replace("track-", "").lower()
    return ValidatedTrackStrategy(
        slug=slug,
        path=path,
        raw_text=raw_text,
        body_markdown=_extract_body_markdown(raw_text),
        frontmatter=fm,
        title=str(fm.get("title") or slug).strip(),
        archetype=str(fm.get("archetype") or "").strip(),
        focus=_as_non_empty_str_list(fm.get("focus")),
        career_stream=career_stream,
        career_levels=career_levels,
        seniority_levels=_as_non_empty_str_list(fm.get("seniority_levels")),
        org_culture=org_culture,
        concurrent_role_policy=cast(ConcurrentRolePolicy, concurrent_raw),
    )


def load_validated_location_strategies(wiki_dir: Path) -> list[ValidatedLocationStrategy]:
    """Load and strictly validate all location strategies from <wiki_dir>/wiki/strategies/locations/."""
    loc_dir = validate_path(wiki_dir / "wiki" / "strategies" / "locations")
    if not loc_dir.is_dir():
        raise ValueError(f"Location strategies directory not found: {loc_dir}")
    files = sorted(f for f in loc_dir.glob("*.md") if not f.name.startswith("."))
    if not files:
        raise ValueError(f"No location strategy files found under {loc_dir}")
    strategies: list[ValidatedLocationStrategy] = []
    for file_path in files:
        safe_file = validate_path(file_path)
        fm = _parse_yaml_frontmatter(safe_file.read_text(encoding="utf-8"))
        strategies.append(_validate_location_frontmatter(wiki_dir, safe_file, fm))
    return strategies


def load_validated_track_strategies(wiki_dir: Path) -> list[ValidatedTrackStrategy]:
    """Load and strictly validate all career-track strategies from <wiki_dir>/wiki/strategies/tracks/."""
    track_dir = validate_path(wiki_dir / "wiki" / "strategies" / "tracks")
    if not track_dir.is_dir():
        raise ValueError(f"Track strategies directory not found: {track_dir}")
    files = sorted(f for f in track_dir.glob("*.md") if not f.name.startswith("."))
    if not files:
        raise ValueError(f"No track strategy files found under {track_dir}")
    strategies: list[ValidatedTrackStrategy] = []
    for file_path in files:
        safe_file = validate_path(file_path)
        fm = _parse_yaml_frontmatter(safe_file.read_text(encoding="utf-8"))
        strategies.append(_validate_track_frontmatter(wiki_dir, safe_file, fm))
    return strategies


def select_concurrent_role_policy(
    analysis: JobAnalysis, resolved_track: ValidatedTrackStrategy | None
) -> tuple[ConcurrentRolePolicy | None, str | None, str | None, TimelinePolicyStatus | None, str]:
    """Resolve date-preserving concurrent-role policy from track frontmatter + startup employer signal."""
    if resolved_track is None:
        return None, None, None, None, _DEFERRED_UNRESOLVED_NOTE

    if resolved_track.concurrent_role_policy == "highlight_ventures":
        return (
            "highlight_ventures",
            "V1_track_frontmatter_highlight_ventures",
            f"Resolved track '{resolved_track.slug}' declares concurrent_role_policy='highlight_ventures'.",
            "dates_preserved_selection_deferred",
            _ADR0012_DATES_PRESERVED_NOTE,
        )

    if analysis.inferred.employer_archetype == "early_stage_startup":
        return (
            "highlight_ventures",
            "V2_early_stage_startup_employer",
            (
                f"Elevated track '{resolved_track.slug}' to 'highlight_ventures' because "
                "JobAnalysis inferred employer_archetype='early_stage_startup'."
            ),
            "dates_preserved_selection_deferred",
            _ADR0012_DATES_PRESERVED_NOTE,
        )

    return (
        "primary_focus",
        "V3_track_frontmatter_primary_focus",
        (
            f"Resolved track '{resolved_track.slug}' declares concurrent_role_policy='primary_focus' "
            f"(employer_archetype='{analysis.inferred.employer_archetype}')."
        ),
        "dates_preserved_selection_deferred",
        _ADR0012_DATES_PRESERVED_NOTE,
    )


def detect_strategy_body_conflicts(
    loc: ValidatedLocationStrategy,
    track: ValidatedTrackStrategy,
) -> list[str]:
    """Inspect strategy prose bodies for ADR-0012 conflicts or candidate-specific transitory text."""
    conflicts: list[str] = []
    if loc.page_limit_mode == "preferred" and _STRICT_PAGE_PROSE_RE.search(loc.body_markdown):
        conflicts.append(
            f"Location strategy '{loc.path.name}' declares page_limit_mode='preferred' but its prose body "
            "contains hard 'STRICTLY ... page' wording; align body prose with frontmatter."
        )
    if _PHONE_RE.search(loc.body_markdown) or _RELOCATION_HEADER_RE.search(loc.body_markdown):
        conflicts.append(
            f"Location strategy '{loc.path.name}' body contains candidate-specific contact or relocation text; "
            "verify it is still accurate for this application."
        )
    if (
        track.concurrent_role_policy == "highlight_ventures"
        and "single unified reverse-chronological" in loc.body_markdown.lower()
    ):
        conflicts.append(
            f"Location strategy '{loc.path.name}' prose mentions a single unified timeline while track "
            f"'{track.slug}' declares concurrent_role_policy='highlight_ventures'; dates remain preserved."
        )
    return conflicts


def build_strategy_directives(
    loc: ValidatedLocationStrategy,
    track: ValidatedTrackStrategy,
    effective_concurrent_policy: ConcurrentRolePolicy,
    concurrent_policy_origin: DirectiveOrigin,
) -> StrategyDirectives:
    """Record declared vs. effective directives, verbatim body prose, and detected body conflicts."""
    reg_meta = RegionalStrategy.from_markdown(loc.raw_text)
    track_meta = TrackStrategy.from_markdown(track.raw_text)
    loc_fm = loc.frontmatter
    track_fm = track.frontmatter

    declared: dict[str, Any] = {
        "max_pages": loc_fm.get("max_pages"),
        "page_limit_mode": loc_fm.get("page_limit_mode"),
        "pdf_template": loc_fm.get("pdf_template"),
        "language_locale": loc_fm.get("language_locale") or loc_fm.get("locale"),
        "section_order": loc_fm.get("section_order"),
        "earlier_career_policy": loc_fm.get("earlier_career_policy"),
        "org_culture": track_fm.get("org_culture"),
        "concurrent_role_policy": track_fm.get("concurrent_role_policy"),
        "career_stream": track_fm.get("career_stream"),
        "career_levels": track_fm.get("career_levels"),
    }
    ecp = reg_meta.earlier_career_policy
    effective: dict[str, Any] = {
        "max_pages": reg_meta.max_pages,
        "page_limit_mode": loc.page_limit_mode,
        "pdf_template": reg_meta.pdf_template,
        "language_locale": reg_meta.language_locale or None,
        "section_order": list(loc.section_order),
        "earlier_career_policy": {
            "cutoff_years_since_end": ecp.cutoff_years_since_end,
            "anchor_tenure_min_years": ecp.anchor_tenure_min_years,
            "relevance_promotion_threshold": ecp.relevance_promotion_threshold,
            "render_mode": ecp.render_mode,
            "include_technologies_line": ecp.include_technologies_line,
        },
        "org_culture": track_meta.org_culture,
        "concurrent_role_policy": effective_concurrent_policy,
        "career_stream": track.career_stream,
        "career_levels": list(track.career_levels),
    }
    origins: dict[str, DirectiveOrigin] = {
        key: ("declared_frontmatter" if declared[key] is not None else "legacy_parser_default")
        for key in declared
    }
    origins["concurrent_role_policy"] = concurrent_policy_origin

    return StrategyDirectives(
        location_strategy_source=str(loc.path),
        track_strategy_source=str(track.path),
        declared=declared,
        effective=effective,
        effective_origins=origins,
        page_limit_mode=loc.page_limit_mode,
        location_body_instructions=loc.body_markdown,
        track_body_instructions=track.body_markdown,
        policy_conflicts=detect_strategy_body_conflicts(loc, track),
    )
