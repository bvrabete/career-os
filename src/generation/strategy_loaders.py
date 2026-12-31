"""Strict YAML frontmatter loaders and directive/venture builders for Stage 1 Step 3."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from generation.state import RegionalStrategy, TrackStrategy
from generation.strategy import _parse_yaml_frontmatter
from schemas.analysis_models import JobAnalysis
from schemas.strategy_models import (
    DirectiveOrigin,
    ParallelVenturePolicy,
    StrategyDirectives,
    TimelinePolicyStatus,
)
from utils import validate_path

_CANONICAL_STREAMS = frozenset(
    {"professional_ic", "people_management", "executive", "operations_support"}
)

_DEFERRED_UNRESOLVED_NOTE = (
    "Parallel venture policy is unresolved until a career track is selected; "
    "ADR-0012 timeline presentation compliance remains deferred."
)
_HIGHLIGHT_ENTREPRENEURIAL_NOTE = (
    "Legacy timeline resolver preserves parallel entrepreneurial ventures under "
    "highlight_entrepreneurial; full ADR-0012 date-immutability overhaul remains deferred."
)
_LEGACY_CLAMPING_NOTE = (
    "WARNING: Legacy strict_single_timeline policy may suppress overlapping startup ventures "
    "or clamp dates in grouping.py; ADR-0012 timeline-immutability compliance remains unresolved."
)


@dataclass(frozen=True)
class ValidatedLocationStrategy:
    """Validated location strategy loaded strictly from YAML frontmatter."""

    slug: str
    path: Path
    raw_text: str
    frontmatter: dict[str, Any]
    regions: list[str]
    aliases: list[str]
    is_fallback: bool
    max_pages: int
    pdf_template: str


@dataclass(frozen=True)
class ValidatedTrackStrategy:
    """Validated career-track strategy loaded strictly from YAML frontmatter."""

    slug: str
    path: Path
    raw_text: str
    frontmatter: dict[str, Any]
    title: str
    career_stream: str
    career_levels: list[str]
    seniority_levels: list[str]
    org_culture: str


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
    pdf_template = str(fm.get("pdf_template") or "").strip()

    if not regions:
        missing.append("regions")
    if not aliases:
        missing.append("aliases")
    if not isinstance(is_fallback, bool):
        missing.append("is_fallback (boolean)")
    if max_pages is None:
        missing.append("max_pages (positive integer)")
    if not pdf_template:
        missing.append("pdf_template")
    if missing or max_pages is None:
        raise ValueError(_migration_hint(wiki_dir, path, missing))

    slug = path.stem.replace("strategy-", "").lower()
    return ValidatedLocationStrategy(
        slug=slug,
        path=path,
        raw_text=path.read_text(encoding="utf-8"),
        frontmatter=fm,
        regions=regions,
        aliases=aliases,
        is_fallback=bool(is_fallback),
        max_pages=max_pages,
        pdf_template=pdf_template,
    )


def _validate_track_frontmatter(
    wiki_dir: Path, path: Path, fm: dict[str, Any]
) -> ValidatedTrackStrategy:
    missing: list[str] = []
    career_stream = str(fm.get("career_stream") or "").strip().lower()
    career_levels = [lv.lower() for lv in _as_non_empty_str_list(fm.get("career_levels"))]
    org_culture = str(fm.get("org_culture") or "").strip().lower()

    if career_stream not in _CANONICAL_STREAMS:
        missing.append("career_stream")
    if not career_levels:
        missing.append("career_levels")
    if not org_culture:
        missing.append("org_culture")
    if missing:
        raise ValueError(_migration_hint(wiki_dir, path, missing))

    slug = path.stem.replace("track-", "").lower()
    return ValidatedTrackStrategy(
        slug=slug,
        path=path,
        raw_text=path.read_text(encoding="utf-8"),
        frontmatter=fm,
        title=str(fm.get("title") or slug).strip(),
        career_stream=career_stream,
        career_levels=career_levels,
        seniority_levels=_as_non_empty_str_list(fm.get("seniority_levels")),
        org_culture=org_culture,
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


def select_parallel_venture_policy(
    analysis: JobAnalysis, resolved_track: ValidatedTrackStrategy | None
) -> tuple[ParallelVenturePolicy | None, str | None, str | None, TimelinePolicyStatus | None, str]:
    """Select legacy parallel_venture_policy only when track is resolved; report truthful ADR-0012 status."""
    if resolved_track is None:
        return None, None, None, None, _DEFERRED_UNRESOLVED_NOTE

    if resolved_track.org_culture == "startup":
        return (
            "highlight_entrepreneurial",
            "V1_track_startup_culture",
            f"Resolved track '{resolved_track.slug}' declares org_culture='startup'.",
            "parallel_ventures_highlighted",
            _HIGHLIGHT_ENTREPRENEURIAL_NOTE,
        )

    if analysis.inferred.employer_archetype == "early_stage_startup":
        return (
            "highlight_entrepreneurial",
            "V2_early_stage_startup_employer",
            "JobAnalysis inferred employer_archetype='early_stage_startup'.",
            "parallel_ventures_highlighted",
            _HIGHLIGHT_ENTREPRENEURIAL_NOTE,
        )

    return (
        "strict_single_timeline",
        "V3_default_corporate_single_timeline",
        (
            f"Resolved track '{resolved_track.slug}' has org_culture='{resolved_track.org_culture}' "
            f"and employer_archetype='{analysis.inferred.employer_archetype}'."
        ),
        "legacy_clamping_active",
        _LEGACY_CLAMPING_NOTE,
    )


def build_strategy_directives(
    loc: ValidatedLocationStrategy,
    track: ValidatedTrackStrategy,
) -> StrategyDirectives:
    """Record both declared frontmatter values and effective parsed directives with explicit origins."""
    reg_meta = RegionalStrategy.from_markdown(loc.raw_text)
    track_meta = TrackStrategy.from_markdown(track.raw_text)
    loc_fm = loc.frontmatter
    track_fm = track.frontmatter

    declared: dict[str, Any] = {
        "max_pages": loc_fm.get("max_pages"),
        "pdf_template": loc_fm.get("pdf_template"),
        "language_locale": loc_fm.get("language_locale") or loc_fm.get("locale"),
        "section_order": loc_fm.get("section_order"),
        "earlier_career_policy": loc_fm.get("earlier_career_policy"),
        "org_culture": track_fm.get("org_culture"),
        "career_stream": track_fm.get("career_stream"),
        "career_levels": track_fm.get("career_levels"),
    }
    ecp = reg_meta.earlier_career_policy
    effective: dict[str, Any] = {
        "max_pages": reg_meta.max_pages,
        "pdf_template": reg_meta.pdf_template,
        "language_locale": reg_meta.language_locale or None,
        "section_order": list(reg_meta.section_order),
        "earlier_career_policy": {
            "cutoff_years_since_end": ecp.cutoff_years_since_end,
            "anchor_tenure_min_years": ecp.anchor_tenure_min_years,
            "relevance_promotion_threshold": ecp.relevance_promotion_threshold,
            "render_mode": ecp.render_mode,
            "include_technologies_line": ecp.include_technologies_line,
        },
        "org_culture": track_meta.org_culture,
        "career_stream": track.career_stream,
        "career_levels": list(track.career_levels),
    }
    origins: dict[str, DirectiveOrigin] = {
        key: ("declared_frontmatter" if declared[key] is not None else "legacy_parser_default")
        for key in declared
    }
    return StrategyDirectives(
        location_strategy_source=str(loc.path),
        track_strategy_source=str(track.path),
        declared=declared,
        effective=effective,
        effective_origins=origins,
    )
