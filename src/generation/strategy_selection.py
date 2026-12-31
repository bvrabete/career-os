"""Stage 1 Step 3: Input-pure deterministic location and career-track strategy selector."""

import logging
from pathlib import Path
import re
from typing import Any, TypeVar

from generation.state import CVPipelineState, RegionalStrategy, TrackStrategy
from generation.strategy_loaders import (
    ValidatedLocationStrategy,
    ValidatedTrackStrategy,
    build_strategy_directives,
    load_validated_location_strategies,
    load_validated_track_strategies,
    select_concurrent_role_policy,
)
from generation.strategy_positioning import (
    build_positioning_brief,
    build_track_advisory_warnings,
)
from kb_config import get_wiki_dir
from schemas.analysis_models import JobAnalysis
from schemas.strategy_models import (
    DirectiveOrigin,
    StrategyCandidate,
    StrategyDecision,
    StrategyResolutionStatus,
)

logger = logging.getLogger(__name__)

_FOUNDING_TITLE_RE = re.compile(r"\b(?:founding|co-founder|cofounder)\b", re.IGNORECASE)

_TStrat = TypeVar("_TStrat", ValidatedLocationStrategy, ValidatedTrackStrategy)
LocationSelection = tuple[
    StrategyResolutionStatus,
    ValidatedLocationStrategy | None,
    str,
    str,
    list[StrategyCandidate],
    bool,
    list[str],
    list[str],
]
TrackSelection = tuple[
    StrategyResolutionStatus,
    ValidatedTrackStrategy | None,
    str,
    str,
    list[StrategyCandidate],
    bool,
    list[str],
]


def _phrase_in_text(phrase: str, text: str) -> bool:
    escaped = re.escape(phrase.strip().lower())
    return bool(escaped and re.search(rf"(?<!\w){escaped}(?!\w)", text.lower()))


def _available_options(pool: list[_TStrat]) -> list[StrategyCandidate]:
    return [
        StrategyCandidate(slug=item.slug, match_kind="available_option", rule_id=None, fit_reason=None)
        for item in pool
    ]


def _resolve_hits(
    hits: list[tuple[_TStrat, str]],
    resolved_rule: str,
    tie_rule: str,
    resolved_prefix: str,
    tie_prefix: str,
    cli_flag: str,
) -> tuple[StrategyResolutionStatus, _TStrat | None, str, str, list[StrategyCandidate]]:
    """Turn 1 hit into a resolved selection or >1 hits into an explicit needs_selection tie."""
    if len(hits) == 1:
        chosen, detail = hits[0]
        reason = f"{resolved_prefix} '{chosen.slug}' ({detail})."
        cand = StrategyCandidate(
            slug=chosen.slug,
            match_kind="matched_candidate",
            rule_id=resolved_rule,
            fit_reason=reason,
        )
        return "resolved", chosen, resolved_rule, reason, [cand]
    cands = [
        StrategyCandidate(
            slug=item.slug,
            match_kind="matched_candidate",
            rule_id=tie_rule,
            fit_reason=detail,
        )
        for item, detail in hits
    ]
    slugs = ", ".join(c.slug for c in cands)
    reason = f"{tie_prefix}: {slugs}. Pass {cli_flag} <slug>."
    return "needs_selection", None, tie_rule, reason, cands


def _find_location_hit(strat: ValidatedLocationStrategy, texts: list[str]) -> str | None:
    tokens = [strat.slug, *strat.regions, *strat.aliases]
    for text in texts:
        for tok in tokens:
            if _phrase_in_text(tok, text):
                return f"matched '{tok}' against '{text}'"
    return None


def _match_location_pool(
    texts: list[str], pool: list[ValidatedLocationStrategy]
) -> list[tuple[ValidatedLocationStrategy, str]]:
    """Return deterministic (strategy, matched_token_description) hits across texts."""
    matches: list[tuple[ValidatedLocationStrategy, str]] = []
    for strat in pool:
        hit = _find_location_hit(strat, texts)
        if hit:
            matches.append((strat, hit))
    return matches


def _find_unmatched_locations(
    host_country: str | None,
    locations: list[str],
    all_strategies: list[ValidatedLocationStrategy],
) -> list[str]:
    """Return deduplicated stated host_country / locations entries that match zero wiki strategies."""
    raw_items = [item.strip() for item in [host_country or "", *locations] if item and item.strip()]
    unmatched: list[str] = []
    seen_lower: set[str] = set()
    for item in raw_items:
        key = item.lower()
        if key in seen_lower:
            continue
        seen_lower.add(key)
        if not _match_location_pool([item], all_strategies):
            unmatched.append(item)
    return unmatched


def _resolve_location_override(
    override: str, strategies: list[ValidatedLocationStrategy]
) -> ValidatedLocationStrategy:
    key = override.strip().lower()
    for strat in strategies:
        if key == strat.slug or key in {a.lower() for a in strat.aliases}:
            return strat
    valid = ", ".join(s.slug for s in strategies)
    raise ValueError(f"Invalid location strategy override '{override}'. Available strategies: {valid}")


def _host_country_conflict_warnings(
    host_country: str,
    locations: list[str],
    chosen: ValidatedLocationStrategy,
    all_strategies: list[ValidatedLocationStrategy],
) -> list[str]:
    other_hits = [
        s.slug for s, _ in _match_location_pool(locations, all_strategies) if s.slug != chosen.slug
    ]
    if not other_hits:
        return []
    return [
        f"host_country '{host_country}' resolved to '{chosen.slug}', while stated.locations "
        f"also matched {other_hits}; pass --strategy <slug> to override."
    ]


def _append_unmatched_warnings(
    warnings: list[str],
    unmatched: list[str],
    host_country: str | None,
    host_country_unmatched_fallthrough: bool,
    chosen: ValidatedLocationStrategy | None,
) -> list[str]:
    out = list(warnings)
    if host_country_unmatched_fallthrough and host_country and chosen is not None:
        out.append(
            f"stated.host_country '{host_country}' did not match any specific location strategy; "
            f"resolved '{chosen.slug}' from stated.locations instead (pass --strategy <slug> to override)."
        )
    if unmatched:
        out.append(f"Unmatched stated location(s) with no wiki strategy coverage: {unmatched}.")
    return out


def select_location_strategy(
    analysis: JobAnalysis,
    strategies: list[ValidatedLocationStrategy],
    strategy_override: str | None = None,
) -> LocationSelection:
    """Deterministically resolve location strategy (L0-L3) using only JobAnalysis, strategies, and override."""
    stated = analysis.stated
    unmatched = _find_unmatched_locations(stated.host_country, stated.locations, strategies)

    if strategy_override and strategy_override.strip():
        chosen = _resolve_location_override(strategy_override, strategies)
        reason = f"Explicitly selected via --strategy '{strategy_override}'."
        cand = StrategyCandidate(
            slug=chosen.slug,
            match_kind="matched_candidate",
            rule_id="L0_cli_override",
            fit_reason=reason,
        )
        return "resolved", chosen, "L0_cli_override", reason, [cand], True, unmatched, []

    specific = [s for s in strategies if not s.is_fallback]
    broad = [s for s in strategies if s.is_fallback]
    host_unmatched_fallthrough = False

    if stated.host_country:
        l1_hits = _match_location_pool([stated.host_country], specific)
        if l1_hits:
            status, chosen_opt, rule, reason, cands = _resolve_hits(
                l1_hits,
                "L1_host_country_specific",
                "L1_host_country_tie",
                "Resolved",
                f"Multiple specific location strategies matched host_country '{stated.host_country}'",
                "--strategy",
            )
            base_warns = (
                _host_country_conflict_warnings(stated.host_country, stated.locations, chosen_opt, strategies)
                if chosen_opt is not None
                else []
            )
            warns = _append_unmatched_warnings(base_warns, unmatched, stated.host_country, False, chosen_opt)
            return status, chosen_opt, rule, reason, cands, False, unmatched, warns
        host_unmatched_fallthrough = True

    if stated.locations:
        l2_hits = _match_location_pool(stated.locations, specific)
        if l2_hits:
            status, chosen_opt, rule, reason, cands = _resolve_hits(
                l2_hits,
                "L2_locations_specific",
                "L2_locations_tie",
                "Resolved",
                f"Multiple specific location strategies matched stated.locations ({stated.locations})",
                "--strategy",
            )
            warns = _append_unmatched_warnings(
                [], unmatched, stated.host_country, host_unmatched_fallthrough, chosen_opt
            )
            return status, chosen_opt, rule, reason, cands, False, unmatched, warns

    all_loc_texts = [t for t in [stated.host_country, *stated.locations] if t]
    if all_loc_texts:
        l3_hits = _match_location_pool(all_loc_texts, broad)
        if l3_hits:
            status, chosen_opt, rule, reason, cands = _resolve_hits(
                l3_hits,
                "L3_broad_region_explicit_match",
                "L3_broad_region_tie",
                "Resolved broad regional strategy",
                f"Multiple broad regional strategies matched {all_loc_texts}",
                "--strategy",
            )
            warns = _append_unmatched_warnings(
                [], unmatched, stated.host_country, host_unmatched_fallthrough, chosen_opt
            )
            return status, chosen_opt, rule, reason, cands, False, unmatched, warns

    avail_slugs = ", ".join(s.slug for s in strategies)
    reason = (
        f"No location strategy matched host_country={stated.host_country!r} or locations={stated.locations}. "
        f"Select explicitly with --strategy <slug> from: {avail_slugs}."
    )
    warns = _append_unmatched_warnings([], unmatched, stated.host_country, False, None)
    return (
        "needs_selection",
        None,
        "L_unmatched_requires_selection",
        reason,
        _available_options(strategies),
        False,
        unmatched,
        warns,
    )


def _resolve_track_override(override: str, tracks: list[ValidatedTrackStrategy]) -> ValidatedTrackStrategy:
    key = override.strip().lower()
    for track in tracks:
        if key == track.slug:
            return track
    valid = ", ".join(t.slug for t in tracks)
    raise ValueError(f"Invalid career track override '{override}'. Available tracks: {valid}")


def _match_track_by_stream_level(
    analysis: JobAnalysis, pool: list[ValidatedTrackStrategy]
) -> tuple[str, list[tuple[ValidatedTrackStrategy, str]]]:
    stream = analysis.inferred.career_stream
    level = analysis.inferred.career_level
    if stream == "unspecified":
        return "", []
    stream_hits = [t for t in pool if t.career_stream == stream]
    if not stream_hits:
        return "", []
    if level != "unspecified":
        level_hits = [t for t in stream_hits if level in t.career_levels]
        if level_hits:
            return "T2_stream_and_level", [
                (t, f"matched career_stream='{stream}' and career_level='{level}' (org_culture='{t.org_culture}')")
                for t in level_hits
            ]
    return "T2_stream_only", [
        (t, f"matched career_stream='{stream}' (career_level='{level}', org_culture='{t.org_culture}')")
        for t in stream_hits
    ]


def _match_track_by_title(
    role: str, pool: list[ValidatedTrackStrategy]
) -> list[tuple[ValidatedTrackStrategy, str]]:
    hits: list[tuple[ValidatedTrackStrategy, str]] = []
    for track in pool:
        for seniority in track.seniority_levels:
            if _phrase_in_text(seniority, role):
                hits.append((track, f"matched role title '{role}' against seniority_level '{seniority}'"))
                break
    return hits


def select_track_strategy(
    analysis: JobAnalysis,
    tracks: list[ValidatedTrackStrategy],
    track_override: str | None = None,
) -> TrackSelection:
    """Deterministically resolve career-track strategy (T0-T3) using only JobAnalysis, tracks, and override."""
    if track_override and track_override.strip():
        chosen = _resolve_track_override(track_override, tracks)
        reason = f"Explicitly selected via --track '{track_override}'."
        cand = StrategyCandidate(
            slug=chosen.slug,
            match_kind="matched_candidate",
            rule_id="T0_cli_override",
            fit_reason=reason,
        )
        return "resolved", chosen, "T0_cli_override", reason, [cand], True, []

    inferred = analysis.inferred
    role = analysis.stated.target_role
    is_startup = inferred.employer_archetype == "early_stage_startup" or bool(_FOUNDING_TITLE_RE.search(role))

    if is_startup:
        startup_hits = [
            (t, f"startup signal (employer_archetype='{inferred.employer_archetype}', target_role='{role}')")
            for t in tracks
            if t.org_culture == "startup"
        ]
        if startup_hits:
            status, chosen_opt, rule, reason, cands = _resolve_hits(
                startup_hits, "T1_startup_archetype", "T1_startup_tie",
                "Resolved", "Multiple startup tracks matched", "--track",
            )
            return status, chosen_opt, rule, reason, cands, False, []

    non_startup = [t for t in tracks if t.org_culture != "startup"]
    candidate_pool = non_startup if non_startup else tracks

    rule_id, stream_hits = _match_track_by_stream_level(analysis, candidate_pool)
    if stream_hits:
        status, chosen_opt, rule, reason, cands = _resolve_hits(
            stream_hits, rule_id, f"{rule_id}_tie", "Resolved", "Multiple career tracks matched", "--track"
        )
        warns = build_track_advisory_warnings(analysis, chosen_opt, tracks) if chosen_opt else []
        return status, chosen_opt, rule, reason, cands, False, warns

    title_hits = _match_track_by_title(role, candidate_pool)
    if title_hits:
        status, chosen_opt, rule, reason, cands = _resolve_hits(
            title_hits, "T3_role_title_seniority", "T3_role_title_tie",
            "Resolved", f"Multiple tracks matched role title '{role}'", "--track",
        )
        warns = build_track_advisory_warnings(analysis, chosen_opt, tracks) if chosen_opt else []
        return status, chosen_opt, rule, reason, cands, False, warns

    avail_slugs = ", ".join(t.slug for t in tracks)
    reason = (
        f"No career track matched career_stream='{inferred.career_stream}', "
        f"career_level='{inferred.career_level}', or role='{role}'. "
        f"Select explicitly with --track <slug> from: {avail_slugs}."
    )
    return "needs_selection", None, "T_unmatched_requires_selection", reason, _available_options(tracks), False, []


def build_strategy_decision(
    analysis: JobAnalysis,
    wiki_dir: Path,
    strategy_override: str | None = None,
    track_override: str | None = None,
    requirements: list[dict[str, Any]] | None = None,
    eligibility_constraints: list[dict[str, Any]] | None = None,
) -> tuple[StrategyDecision, ValidatedLocationStrategy | None, ValidatedTrackStrategy | None]:
    """Compute a complete, inspectable StrategyDecision from JobAnalysis + Step 1B requirements + wiki strategies."""
    loc_strategies = load_validated_location_strategies(wiki_dir)
    track_strategies = load_validated_track_strategies(wiki_dir)

    loc_status, loc_chosen, loc_rule, loc_reason, loc_cands, loc_ovr, unmatched, loc_warns = (
        select_location_strategy(analysis, loc_strategies, strategy_override=strategy_override)
    )
    trk_status, trk_chosen, trk_rule, trk_reason, trk_cands, trk_ovr, trk_warns = select_track_strategy(
        analysis, track_strategies, track_override=track_override
    )
    brief = (
        build_positioning_brief(
            analysis, trk_chosen, track_strategies,
            requirements=requirements, eligibility_constraints=eligibility_constraints,
        )
        if trk_chosen
        else None
    )
    extra_warns: list[str] = []
    if requirements is None:
        extra_warns.append(
            "Step 1B requirements were not supplied; PositioningBrief reflects Step 1A + track strategy only."
        )
    conc_pol, conc_rule, conc_reason, timeline_status, compliance_note = select_concurrent_role_policy(
        analysis, trk_chosen
    )
    conc_origin: DirectiveOrigin = (
        "startup_employer_override"
        if conc_rule == "V2_early_stage_startup_employer"
        else "declared_frontmatter"
    )
    directives = (
        build_strategy_directives(loc_chosen, trk_chosen, conc_pol, conc_origin)
        if (loc_chosen and trk_chosen and conc_pol is not None)
        else None
    )

    decision = StrategyDecision(
        location_status=loc_status,
        target_region=loc_chosen.slug if loc_chosen else None,
        region_rule_id=loc_rule,
        region_reason=loc_reason,
        region_candidates=loc_cands,
        region_override_applied=loc_ovr,
        unmatched_locations=unmatched,
        track_status=trk_status,
        target_track=trk_chosen.slug if trk_chosen else None,
        track_rule_id=trk_rule,
        track_reason=trk_reason,
        track_candidates=trk_cands,
        track_override_applied=trk_ovr,
        positioning_brief=brief,
        concurrent_role_policy=conc_pol,
        concurrent_role_rule_id=conc_rule,
        concurrent_role_reason=conc_reason,
        timeline_policy_status=timeline_status,
        adr0012_timeline_compliance_note=compliance_note,
        directives=directives,
        warnings=[*loc_warns, *trk_warns, *extra_warns],
    )
    return decision, loc_chosen, trk_chosen


def node_strategy_selector(state: CVPipelineState) -> dict[str, Any]:
    """Stage 1 Step 3: Deterministically resolve location/track strategies from JobAnalysis + Step 1B + wiki rules."""
    logger.info("--- STAGE 1C: STRATEGY SELECTOR ---")
    raw_analysis = state.get("job_analysis")
    if not raw_analysis:
        raise ValueError("Strategy selector requires job_analysis from job_analyzer.")
    analysis = JobAnalysis.model_validate(raw_analysis)

    raw_reqs = state.get("requirements")
    reqs = [r for r in raw_reqs if isinstance(r, dict)] if isinstance(raw_reqs, list) else None
    raw_eligs = state.get("eligibility_constraints")
    eligs = [e for e in raw_eligs if isinstance(e, dict)] if isinstance(raw_eligs, list) else None

    wiki_dir = get_wiki_dir()
    decision, loc_chosen, trk_chosen = build_strategy_decision(
        analysis=analysis,
        wiki_dir=wiki_dir,
        strategy_override=state.get("strategy_override"),
        track_override=state.get("track_override"),
        requirements=reqs,
        eligibility_constraints=eligs,
    )

    output: dict[str, Any] = {"strategy_decision": decision.model_dump()}
    if loc_chosen is not None:
        output["target_region"] = loc_chosen.slug
        output["strategy_info"] = loc_chosen.raw_text
        output["strategy_metadata"] = RegionalStrategy.from_markdown(loc_chosen.raw_text)
        output["pdf_template"] = loc_chosen.pdf_template
    if trk_chosen is not None:
        output["target_track"] = trk_chosen.slug
        output["track_strategy_info"] = trk_chosen.raw_text
        output["track_strategy_metadata"] = TrackStrategy.from_markdown(trk_chosen.raw_text)
    if decision.concurrent_role_policy is not None:
        output["parallel_venture_policy"] = decision.concurrent_role_policy
    return output
