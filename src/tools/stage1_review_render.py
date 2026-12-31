"""Markdown renderers for Stage 1A, Stage 1B, and Stage 1C human review reports."""

from typing import Any


def _format_metadata_line(label: str, meta: dict[str, Any]) -> str:
    """Format one concise metadata summary line for a Stage 1 LLM call."""
    sha = str(meta.get("prompt_sha256") or "")[:12]
    return (
        f"- **{label}:** step=`{meta.get('step')}` | model=`{meta.get('provider')}/{meta.get('model_name')}` | "
        f"reasoning=`{meta.get('reasoning_effort')}` | prompt=`{meta.get('prompt_file')}` (`{sha}`) | "
        f"utc=`{meta.get('timestamp_utc')}`"
    )


def render_stage1a_markdown(jd_label: str, state: dict[str, Any]) -> str:
    """Render Step 1A (`job_analysis`) as structured, human-reviewable Markdown."""
    ja = state.get("job_analysis") or {}
    stated = ja.get("stated") or {}
    inferred = ja.get("inferred") or {}
    leadership = inferred.get("leadership") or {}
    meta = (state.get("stage1_run_metadata") or {}).get("job_analyzer") or {}

    resps = stated.get("stated_responsibilities") or []
    uncertain = [
        f"stated.{k}={v!r}" for k, v in stated.items() if v in (None, "unknown", "unspecified")
    ] + [
        f"inferred.{k}={v!r}" for k, v in inferred.items() if v in (None, "unknown", "unspecified")
    ]
    archive_slug = state.get("archive_organization_slug") or state.get("target_organization_slug")

    lines = [
        f"# Stage 1A — Job Analysis (`{jd_label}`)",
        "",
        "## Run Metadata",
        f"- **Run ID:** `{state.get('run_id', 'untracked')}`",
        _format_metadata_line("job_analyzer", meta),
        "",
        "## Stated JD Facts",
        f"- **Role:** {stated.get('target_role')}",
        (
            f"- **Employer:** {stated.get('target_employer_name')} "
            f"(stated slug: `{stated.get('target_organization_slug')}` | archive slug: `{archive_slug}`)"
        ),
        f"- **Unnamed Employer Descriptor:** {stated.get('unnamed_employer_descriptor')}",
        (
            f"- **Posting Type:** `{stated.get('posting_organization_type')}` | "
            f"**Agency:** {stated.get('recruitment_agency_name')}"
        ),
        f"- **Host Country:** {stated.get('host_country')} | **Locations:** {stated.get('locations')}",
        (
            f"- **Work Mode:** `{stated.get('work_mode')}` | "
            f"**Contract:** `{stated.get('employment_contract')}` | "
            f"**Schedule:** {stated.get('working_schedule')}"
        ),
        f"- **Stated Responsibilities ({len(resps)}):**",
        *[f"  {idx}. {resp}" for idx, resp in enumerate(resps, start=1)],
        "",
        "## Technical Leadership vs. People Management",
        (
            f"- **Direct Reports:** `{leadership.get('has_direct_reports')}` | "
            f"**Role Balance:** `{leadership.get('role_balance')}`"
        ),
        f"- **People Management Signals:** {leadership.get('people_management_signals')}",
        f"- **Technical Leadership Signals:** {leadership.get('technical_leadership_signals')}",
        f"- **Assessment Summary:** {leadership.get('assessment_summary')}",
        "",
        "## Inferred Context",
        f"- **Career Stream / Level:** `{inferred.get('career_stream')}` / `{inferred.get('career_level')}`",
        f"- **Employer Archetype:** `{inferred.get('employer_archetype')}`",
        f"- **Job Family / Industry:** {inferred.get('job_family')} / {inferred.get('industry_domain')}",
        f"- **Persona:** {inferred.get('persona')}",
        f"- **Keywords ({len(inferred.get('keywords') or [])}):** {inferred.get('keywords')}",
        f"- **Expectations:** {inferred.get('expectations')}",
        f"- **Interpretation Notes:** {inferred.get('interpretation_notes')}",
        "",
        f"## Explicit Uncertainty Fields ({len(uncertain)})",
        *(["- " + item for item in uncertain] if uncertain else ["- None"]),
        "",
    ]
    return "\n".join(lines)


def _presence_badge(flag: bool | None) -> str:
    """Format a nullable presence-check boolean cleanly."""
    return "—" if flag is None else ("✓" if flag else "✗")


def _count_field(items: list[dict[str, Any]], key: str) -> dict[str, int]:
    """Count occurrences of string values for one key across requirement dicts."""
    counts: dict[str, int] = {}
    for item in items:
        val = str(item.get(key) or "unknown")
        counts[val] = counts.get(val, 0) + 1
    return counts


def _render_requirement_block(req: dict[str, Any]) -> list[str]:
    """Format one requirement entry with Boolean logic, caveats, and multi-passage quotes."""
    elig = "ELIGIBLE" if req.get("eligible_for_selection") else "EXCLUDED"
    sec = _presence_badge(req.get("source_section_verified"))
    lbl = _presence_badge(req.get("employer_label_verified"))
    alts = req.get("alternatives") or []
    alt_suffix = f" | **Alternatives:** {alts}" if alts else ""
    caveat_suffix = f" | **Caveat:** {req.get('caveat')}" if req.get("caveat") else ""
    extra_quotes = req.get("additional_source_texts") or []
    lines = [
        f"### [{req.get('id')}] ({elig}) {req.get('text')}",
        (
            f"- **Stated Level:** `{req.get('stated_requirement_level')}` | "
            f"**Inferred Priority:** `{req.get('priority')}` (weight: `{req.get('weight')}`) | "
            f"**Category:** `{req.get('category')}` | "
            f"**Match Logic:** `{req.get('match_logic', 'all')}`{alt_suffix}{caveat_suffix}"
        ),
        (
            f"- **Ownership:** {req.get('required_ownership')} | "
            f"**Quote Status:** `{req.get('source_quote_status')}` | "
            f"**Heading (presence):** {sec} (`{req.get('source_section')}`) | "
            f"**Label (presence):** {lbl} (`{req.get('employer_label_text')}`)"
        ),
        f"- **Rationale:** {req.get('importance_rationale')}",
        f"- **Keywords:** {req.get('keywords')}",
        f"- **Quote:** `{req.get('source_text')}`",
    ]
    if extra_quotes:
        joined = " | ".join(f"`{q}`" for q in extra_quotes)
        lines.append(f"- **Additional Quotes ({len(extra_quotes)}):** {joined}")
    lines.append("")
    return lines


def _render_eligibility_block(item: dict[str, Any]) -> list[str]:
    """Format one eligibility or engagement logistics constraint separately from career requirements."""
    sec = _presence_badge(item.get("source_section_verified"))
    lbl = _presence_badge(item.get("employer_label_verified"))
    return [
        (
            f"- **[{item.get('id')}] (`{item.get('constraint_type')}` | "
            f"`{item.get('stated_requirement_level')}`)** {item.get('text')} — "
            f"quote=`{item.get('source_quote_status')}`, heading={sec} (`{item.get('source_section')}`), "
            f"label={lbl} (`{item.get('employer_label_text')}`): `{item.get('source_text')}`"
        )
    ]


def render_stage1b_markdown(jd_label: str, state: dict[str, Any]) -> str:
    """Render Step 1B (`requirements`, `eligibility_constraints`, and presence-only checks) as Markdown."""
    reqs = [r for r in (state.get("requirements") or []) if isinstance(r, dict)]
    eligs = [e for e in (state.get("eligibility_constraints") or []) if isinstance(e, dict)]
    excluded = [r for r in (state.get("excluded_unverified_requirements") or []) if isinstance(r, dict)]
    warnings = [str(w) for w in (state.get("traceability_warnings") or [])]
    meta_all = state.get("stage1_run_metadata") or {}
    verified = sum(1 for r in reqs if r.get("eligible_for_selection"))

    lines = [
        f"# Stage 1B — Requirement Extraction (`{jd_label}`)",
        "",
        "## Run Metadata",
        f"- **Run ID:** `{state.get('run_id', 'untracked')}`",
    ]
    if state.get("parent_step1a_json"):
        lines.append(f"- **Parent Step 1A JSON:** `{state.get('parent_step1a_json')}`")
    if state.get("parent_step1b_json"):
        lines.append(f"- **Parent Step 1B JSON:** `{state.get('parent_step1b_json')}`")
    if "job_analyzer" in meta_all:
        lines.append(_format_metadata_line("job_analyzer", meta_all["job_analyzer"]))
    if "requirement_extractor" in meta_all:
        lines.append(_format_metadata_line("requirement_extractor", meta_all["requirement_extractor"]))

    lines.extend([
        "",
        "## Summary",
        (
            f"- **Quote-Verified Eligible:** {verified}/{len(reqs)} "
            f"({len(excluded)} excluded from selection) | "
            f"**Eligibility / Logistics Gates:** {len(eligs)}"
        ),
        f"- **Employer-Stated Levels:** {_count_field(reqs, 'stated_requirement_level')}",
        f"- **System-Inferred Priorities:** {_count_field(reqs, 'priority')}",
        "- *Note: Heading and label flags check string presence in the JD only, not semantic applicability.*",
        "",
        "## Extracted Requirements",
    ])
    if verified == 0:
        lines.extend([
            (
                "> **Warning:** 0 quote-verified requirements; inspectable here, "
                "but a full pipeline run would stop before evidence mapping."
            ),
            "",
        ])
    for req in reqs:
        lines.extend(_render_requirement_block(req))
    lines.append(f"## Eligibility & Logistics ({len(eligs)})")
    if eligs:
        for item in eligs:
            lines.extend(_render_eligibility_block(item))
    else:
        lines.append("- None stated.")
    lines.append("")
    if warnings:
        lines.extend(["## Traceability Warnings", *[f"- {w}" for w in warnings], ""])
    return "\n".join(lines)


def _render_candidate_lines(candidates: list[dict[str, Any]]) -> list[str]:
    if not candidates:
        return ["- None"]
    lines: list[str] = []
    for cand in candidates:
        kind = cand.get("match_kind")
        slug = cand.get("slug")
        if kind == "matched_candidate":
            lines.append(f"- `{slug}` (`matched_candidate` via `{cand.get('rule_id')}`): {cand.get('fit_reason')}")
        else:
            lines.append(f"- `{slug}` (`available_option` — unmatched manual option; `fit_reason=None`)")
    return lines


def _render_positioning_section(brief: dict[str, Any] | None) -> list[str]:
    if not brief:
        return [
            "## Hybrid Positioning Brief",
            "- *Unresolved (`positioning_brief=None`) until a career track is selected.*",
            "",
        ]
    remit_notes = [str(n) for n in (brief.get("remit_notes") or [])]
    core_priorities = [str(p) for p in (brief.get("job_core_priorities") or [])]
    preferred_diffs = [str(p) for p in (brief.get("job_preferred_differentiators") or [])]
    elig_gates = [str(g) for g in (brief.get("eligibility_gates") or [])]
    return [
        "## Hybrid & Job-Specific Positioning Brief",
        (
            f"- **Primary Track:** `{brief.get('primary_track')}` | "
            f"**Secondary Track:** `{brief.get('secondary_track')}` | "
            f"**Role Balance:** `{brief.get('role_balance')}` | "
            f"**Scale Context:** `{brief.get('scale_context')}`"
        ),
        f"- **Primary Track Emphasis:** {brief.get('primary_emphasis')}",
        f"- **Secondary Track Emphasis:** {brief.get('secondary_emphasis')}",
        "- **Remit Notes:**",
        *([f"  - {note}" for note in remit_notes] if remit_notes else ["  - None"]),
        f"- **Job Core Priorities (Top Verified Essential, {len(core_priorities)}):**",
        *([f"  - {item}" for item in core_priorities] if core_priorities else ["  - None supplied"]),
        f"- **Job Preferred Differentiators (Verified Explicit-Preferred, {len(preferred_diffs)}):**",
        *([f"  - {item}" for item in preferred_diffs] if preferred_diffs else ["  - None stated"]),
        f"- **Eligibility / Logistics Gates ({len(elig_gates)}):**",
        *([f"  - {item}" for item in elig_gates] if elig_gates else ["  - None stated"]),
        "",
    ]


def _render_directives_section(directives: dict[str, Any] | None) -> list[str]:
    if not directives:
        return [
            "## Directives (Declared vs. Effective)",
            "- *Unresolved (`directives=None`) until both location and career-track strategies are resolved.*",
            "",
        ]
    declared = directives.get("declared") or {}
    effective = directives.get("effective") or {}
    origins = directives.get("effective_origins") or {}
    conflicts = [str(c) for c in (directives.get("policy_conflicts") or [])]
    loc_body = str(directives.get("location_body_instructions") or "").strip()
    trk_body = str(directives.get("track_body_instructions") or "").strip()
    lines = [
        "## Directives (Declared vs. Effective)",
        f"- **Location Source:** `{directives.get('location_strategy_source')}`",
        f"- **Track Source:** `{directives.get('track_strategy_source')}`",
        f"- **Page Limit Mode:** `{directives.get('page_limit_mode')}`",
        "",
        "| Directive | Declared (Frontmatter) | Effective (Runtime) | Origin |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for key in declared:
        lines.append(f"| `{key}` | `{declared.get(key)!r}` | `{effective.get(key)!r}` | `{origins.get(key)}` |")
    lines.extend([
        "",
        f"### Detected Body Policy Conflicts & Verification Reminders ({len(conflicts)})",
        *([f"- {c}" for c in conflicts] if conflicts else ["- None"]),
        "",
        "### Location Strategy Body Instructions (Verbatim)",
        "```markdown",
        loc_body or "(empty)",
        "```",
        "",
        "### Career-Track Strategy Body Instructions (Verbatim)",
        "```markdown",
        trk_body or "(empty)",
        "```",
        "",
    ])
    return lines


def render_stage1c_markdown(jd_label: str, state: dict[str, Any]) -> str:
    """Render Step 1C (`strategy_decision`) as structured, human-reviewable Markdown."""
    dec = state.get("strategy_decision") or {}
    loc_cands = [c for c in (dec.get("region_candidates") or []) if isinstance(c, dict)]
    trk_cands = [c for c in (dec.get("track_candidates") or []) if isinstance(c, dict)]
    unmatched = [str(u) for u in (dec.get("unmatched_locations") or [])]
    warnings = [str(w) for w in (dec.get("warnings") or [])]

    lines = [
        f"# Stage 1C — Deterministic Strategy Selection (`{jd_label}`)",
        "",
        "## Run Metadata",
        f"- **Run ID:** `{state.get('run_id', 'untracked')}`",
        f"- **Wiki Dir:** `{state.get('wiki_dir')}`",
        f"- **Overrides:** `--strategy={state.get('strategy_override')}` | `--track={state.get('track_override')}`",
    ]
    if state.get("parent_step1a_json"):
        lines.append(f"- **Parent Step 1A JSON:** `{state.get('parent_step1a_json')}`")
    if state.get("parent_step1b_json"):
        lines.append(f"- **Parent Step 1B JSON:** `{state.get('parent_step1b_json')}`")

    lines.extend([
        "",
        "## Location Strategy",
        (
            f"- **Status:** `{dec.get('location_status')}` | "
            f"**Target Region:** `{dec.get('target_region')}` | "
            f"**Rule:** `{dec.get('region_rule_id')}` | "
            f"**Override Applied:** `{dec.get('region_override_applied')}`"
        ),
        f"- **Reason:** {dec.get('region_reason')}",
        f"- **Unmatched Stated Locations ({len(unmatched)}):** {unmatched}",
        "- **Candidates / Options:**",
        *["  " + line for line in _render_candidate_lines(loc_cands)],
        "",
        "## Career-Track Strategy",
        (
            f"- **Status:** `{dec.get('track_status')}` | "
            f"**Target Track:** `{dec.get('target_track')}` | "
            f"**Rule:** `{dec.get('track_rule_id')}` | "
            f"**Override Applied:** `{dec.get('track_override_applied')}`"
        ),
        f"- **Reason:** {dec.get('track_reason')}",
        "- **Candidates / Options:**",
        *["  " + line for line in _render_candidate_lines(trk_cands)],
        "",
        *_render_positioning_section(dec.get("positioning_brief")),
        "## Concurrent-Role & Timeline Policy (ADR-0012)",
        (
            f"- **Policy:** `{dec.get('concurrent_role_policy')}` | "
            f"**Rule:** `{dec.get('concurrent_role_rule_id')}` | "
            f"**Timeline Status:** `{dec.get('timeline_policy_status')}`"
        ),
        f"- **Reason:** {dec.get('concurrent_role_reason')}",
        f"- **ADR-0012 Compliance Note:** {dec.get('adr0012_timeline_compliance_note')}",
        "",
        *_render_directives_section(dec.get("directives")),
        f"## Advisory Warnings ({len(warnings)})",
        *([f"- {w}" for w in warnings] if warnings else ["- None"]),
        "",
    ])
    return "\n".join(lines)
