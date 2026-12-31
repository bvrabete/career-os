"""Deterministic hybrid-role and job-specific PositioningBrief builders for Stage 1 Step 3."""

import re
from typing import Any

from generation.strategy_loaders import ValidatedTrackStrategy
from schemas.analysis_models import JobAnalysis
from schemas.strategy_models import PositioningBrief

_SENIOR_EXEC_TITLE_RE = re.compile(
    r"\b(?:head of|unit lead|director|vp|vice president|chief|cto|cfo|coo|cio|ciso)\b",
    re.IGNORECASE,
)
MAX_CORE_PRIORITIES = 8


def _find_lead_ic_track(tracks: list[ValidatedTrackStrategy]) -> ValidatedTrackStrategy | None:
    for track in tracks:
        if (
            track.career_stream == "professional_ic"
            and "lead_principal" in track.career_levels
            and track.org_culture != "startup"
        ):
            return track
    return None


def _find_exec_track(tracks: list[ValidatedTrackStrategy]) -> ValidatedTrackStrategy | None:
    for track in tracks:
        if track.career_stream == "executive":
            return track
    return None


def _format_track_emphasis(track: ValidatedTrackStrategy) -> str:
    label = track.archetype or track.title
    if track.focus:
        return f"{label} ({', '.join(track.focus[:5])})"
    return label


def _extract_core_priorities(requirements: list[dict[str, Any]]) -> list[str]:
    """Select top quote-verified essential requirements ordered by descending weight."""
    eligible_essential: list[tuple[float, int, dict[str, Any]]] = []
    for idx, req in enumerate(requirements):
        if not isinstance(req, dict) or req.get("eligible_for_selection") is not True:
            continue
        if str(req.get("priority") or "").strip().lower() != "essential":
            continue
        weight = float(req.get("weight") or 0.0)
        eligible_essential.append((weight, idx, req))

    eligible_essential.sort(key=lambda item: (-item[0], item[1]))
    lines: list[str] = []
    for weight, _idx, req in eligible_essential[:MAX_CORE_PRIORITIES]:
        rid = str(req.get("id") or "req").strip()
        cat = str(req.get("category") or "general").strip()
        text = str(req.get("text") or "").strip()
        if text:
            lines.append(f"[{rid}] (weight={weight:g}, {cat}) {text}")
    return lines


def _extract_preferred_differentiators(requirements: list[dict[str, Any]]) -> list[str]:
    """Collect all quote-verified explicit_preferred requirements with alternatives/caveat context."""
    lines: list[str] = []
    for req in requirements:
        if not isinstance(req, dict) or req.get("eligible_for_selection") is not True:
            continue
        if str(req.get("stated_requirement_level") or "").strip().lower() != "explicit_preferred":
            continue
        rid = str(req.get("id") or "req").strip()
        text = str(req.get("text") or "").strip()
        if not text:
            continue
        meta_parts = ["preferred"]
        logic = str(req.get("match_logic") or "").strip().lower()
        alts = [str(a).strip() for a in (req.get("alternatives") or []) if str(a).strip()]
        if alts:
            meta_parts.append(f"{logic or 'any'} of: {', '.join(alts)}")
        caveat = str(req.get("caveat") or "").strip()
        if caveat:
            meta_parts.append(f"caveat: {caveat}")
        lines.append(f"[{rid}] ({' | '.join(meta_parts)}) {text}")
    return lines


def _extract_eligibility_gates(constraints: list[dict[str, Any]]) -> list[str]:
    """Collect all quote-verified eligibility and engagement logistics gates."""
    lines: list[str] = []
    for item in constraints:
        if not isinstance(item, dict) or item.get("source_quote_verified") is not True:
            continue
        eid = str(item.get("id") or "elig").strip()
        ctype = str(item.get("constraint_type") or "other").strip()
        level = str(item.get("stated_requirement_level") or "not_stated").strip()
        text = str(item.get("text") or "").strip()
        if text:
            lines.append(f"[{eid}] ({ctype} | {level}) {text}")
    return lines


def build_positioning_brief(
    analysis: JobAnalysis,
    chosen: ValidatedTrackStrategy,
    all_tracks: list[ValidatedTrackStrategy],
    requirements: list[dict[str, Any]] | None = None,
    eligibility_constraints: list[dict[str, Any]] | None = None,
) -> PositioningBrief:
    """Build deterministic hybrid-role + Step 1B job-specific positioning brief (at most one secondary_track)."""
    role = analysis.stated.target_role
    leadership = analysis.inferred.leadership
    balance = leadership.role_balance
    secondary_track: str | None = None
    secondary_emphasis: str | None = None

    if chosen.career_stream == "people_management":
        lead_ic = _find_lead_ic_track(all_tracks)
        exec_trk = _find_exec_track(all_tracks)
        if balance == "hands_on_manager" and lead_ic is not None:
            secondary_track = lead_ic.slug
            secondary_emphasis = (
                f"Preserve hands-on technical depth and architecture ({_format_track_emphasis(lead_ic)}) "
                "alongside team delivery and people leadership."
            )
        elif _SENIOR_EXEC_TITLE_RE.search(role) and exec_trk is not None:
            secondary_track = exec_trk.slug
            secondary_emphasis = (
                f"Reflect senior/unit-level strategic scope ({_format_track_emphasis(exec_trk)})."
            )
    elif chosen.career_stream == "professional_ic" and leadership.people_management_signals:
        signals = "; ".join(leadership.people_management_signals[:3])
        secondary_emphasis = (
            f"Note emerging/optional team-building scope without overclaiming formal line management: {signals}."
        )

    remit_notes: list[str] = []
    if analysis.stated.working_schedule:
        remit_notes.append(f"Stated remit/schedule: {analysis.stated.working_schedule}")
    if leadership.assessment_summary:
        remit_notes.append(leadership.assessment_summary)

    reqs_list = requirements or []
    eligs_list = eligibility_constraints or []

    return PositioningBrief(
        primary_track=chosen.slug,
        secondary_track=secondary_track,
        role_balance=balance,
        primary_emphasis=_format_track_emphasis(chosen),
        secondary_emphasis=secondary_emphasis,
        scale_context=analysis.inferred.employer_archetype,
        remit_notes=remit_notes,
        job_core_priorities=_extract_core_priorities(reqs_list),
        job_preferred_differentiators=_extract_preferred_differentiators(reqs_list),
        eligibility_gates=_extract_eligibility_gates(eligs_list),
    )


def build_track_advisory_warnings(
    analysis: JobAnalysis,
    chosen: ValidatedTrackStrategy,
    all_tracks: list[ValidatedTrackStrategy],
) -> list[str]:
    """Emit actionable override advisories for senior/unit titles and hands_on_manager roles."""
    if chosen.career_stream != "people_management":
        return []
    warnings: list[str] = []
    role = analysis.stated.target_role
    balance = analysis.inferred.leadership.role_balance
    exec_trk = _find_exec_track(all_tracks)
    if exec_trk is not None and _SENIOR_EXEC_TITLE_RE.search(role):
        warnings.append(
            f"Role title '{role}' carries senior/unit-level phrasing while career_stream/level resolved "
            f"to '{chosen.slug}'; pass --track {exec_trk.slug} if executive framing is preferred."
        )
    lead_ic = _find_lead_ic_track(all_tracks)
    if lead_ic is not None and balance == "hands_on_manager":
        warnings.append(
            f"role_balance='hands_on_manager' combines hands-on delivery with team management "
            f"(resolved '{chosen.slug}' with secondary_track='{lead_ic.slug}'); "
            f"pass --track {lead_ic.slug} if IC-led technical framing should lead."
        )
    return warnings
