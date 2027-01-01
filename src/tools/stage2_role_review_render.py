"""Markdown report renderers for Stage 2A single-role evidence assessments and failed feasibility runs."""

from typing import Any

from generation.state import JobRequirement
from schemas.assessment_models import (
    AssessmentSourcePassage,
    EvidenceAssessmentLink,
    RoleAssessmentInputBundle,
    RoleAssessmentOutput,
    RoleRequirementAssessment,
    Stage2FailedFeasibilityRecord,
)


def _render_link_block(
    link: EvidenceAssessmentLink,
    passages_by_id: dict[str, AssessmentSourcePassage],
    label: str,
) -> list[str]:
    passage = passages_by_id.get(link.passage_id)
    lines = [
        f"- **{label}** `{link.passage_id}` (`{link.source_ref}`)",
        f"  - Role / Attribution / Support: `{link.evidence_role}` | `{link.attribution_status}` | `{link.passage_support_type}`",
        f"  - Quoted Excerpt: `{link.quoted_excerpt}`",
    ]
    if link.matched_alternatives:
        lines.append(f"  - Matched Alternatives: `{', '.join(link.matched_alternatives)}`")
    if link.candidate_contribution is not None:
        lines.append(f"  - Candidate Contribution: {link.candidate_contribution}")
    lines.append(f"  - Supported Scope: {link.supported_scope}")
    if link.attribution_or_status_notes:
        lines.append(f"  - Attribution / Status Notes: {link.attribution_or_status_notes}")
    if passage is not None:
        raw_sources = ", ".join(passage.source_files) if passage.source_files else "(none)"
        lines.append(
            f"  - Source Provenance: role_membership=`{passage.role_membership}` | "
            f"section=`{' > '.join(passage.section_path)}` | "
            f"status=`{passage.passage_delivery_status or 'n/a'}` | raw_sources=`{raw_sources}`"
        )
        quoted = "\n".join(f"    > {ln}" for ln in passage.verbatim_text.splitlines())
        lines.append("  - Verbatim Cited Passage:")
        lines.append(quoted)
    return lines


def _collect_review_notices(
    output: RoleAssessmentOutput,
    bundle: RoleAssessmentInputBundle,
) -> list[str]:
    notices: list[str] = []
    card_only = [a.slug for a in bundle.linked_assets if a.inspection_depth == "context_card_only"]
    if card_only:
        notices.append(
            f"Context-card-only inspection on: {', '.join(card_only)} "
            "(discovery aid only, NOT proof of absence; re-run with --expand-asset <slug> for full text)."
        )
    for item in output.requirement_assessments:
        if item.overall_match_type == "direct" and not any(
            lnk.evidence_role == "candidate_action" for lnk in item.supporting_evidence
        ):
            notices.append(
                f"[{item.requirement_id}] Rated 'direct' with zero 'candidate_action' links "
                "(contextual evidence only — verify whether personal ownership is required)."
            )
        if item.recommended_drilldown_assets:
            notices.append(
                f"[{item.requirement_id}] Recommended full-text drill-down on: "
                f"{', '.join(item.recommended_drilldown_assets)}"
            )
    return notices


def _render_requirement_detail(
    item: RoleRequirementAssessment,
    req: JobRequirement,
    passages_by_id: dict[str, AssessmentSourcePassage],
) -> list[str]:
    lines = [
        f"### `{item.requirement_id}` — `{item.overall_match_type}` ({req.stated_requirement_level}, {req.priority}, weight={req.weight})",
        f"- **Requirement:** {req.text}",
        f"- **Match Logic:** `{req.match_logic}`"
        + (f" | **Alternatives:** `{', '.join(req.alternatives)}`" if req.alternatives else "")
        + (f" | **Caveat:** {req.caveat}" if req.caveat else ""),
        f"- **Assessment Summary:** {item.assessment_summary}",
    ]
    if item.matched_alternatives:
        lines.append(f"- **Matched Alternatives:** `{', '.join(item.matched_alternatives)}`")
    if item.not_established_in_inspected_material:
        lines.append(f"- **Not Established in Inspected Material:** {item.not_established_in_inspected_material}")
    if item.status_or_attribution_caveats:
        lines.append(f"- **Status / Attribution Caveats:** {item.status_or_attribution_caveats}")
    if item.recommended_drilldown_assets:
        lines.append(f"- **Recommended Drill-Down Assets:** `{', '.join(item.recommended_drilldown_assets)}`")
    if item.clause_assessments:
        lines.append("- **Clause Coverage:**")
        for clause in item.clause_assessments:
            req_tag = "required" if clause.required_for_direct else "optional/alt"
            note_part = f" — {clause.notes}" if clause.notes else ""
            lines.append(f"  - `{clause.status}` ({req_tag}): {clause.clause}{note_part}")

    if item.supporting_evidence:
        lines.append("\n**Supporting Evidence:**")
        for link in item.supporting_evidence:
            lines.extend(_render_link_block(link, passages_by_id, "Supporting"))
    if item.context_evidence:
        lines.append("\n**Contextual Evidence (Non-Supporting Background / Boundary):**")
        for link in item.context_evidence:
            lines.extend(_render_link_block(link, passages_by_id, "Context"))
    lines.append("")
    return lines


def render_role_assessment_markdown(
    output: RoleAssessmentOutput,
    bundle: RoleAssessmentInputBundle,
    verified_requirements: list[JobRequirement],
    run_metadata: dict[str, Any],
) -> str:
    """Render a complete human-reviewable Markdown walkthrough report for Stage 2A."""
    step_cfg = run_metadata.get("step_config") or {}
    lines = [
        f"# Stage 2A Single-Role Evidence Assessment — `{bundle.role_slug}`",
        "",
        "> **Verification Boundary:** Deterministic `kb-validate` and handoff checks verify schema structure, "
        "`(passage_id, source_ref)` pairing, verbatim `quoted_excerpt` presence inside the cited passage, "
        "authoritative `role_membership`, strict action/context partitioning, clause-to-match consistency, "
        "1-to-1 requirement coverage, and attribution guards only. They do **not** prove semantic entailment "
        "or that each stated contribution is fully supported by the excerpt — review every rating against "
        "the verbatim passages and raw `source_files` below.",
        "",
        "## Reproducibility & Bundle Telemetry",
        f"- **Timestamp (UTC):** `{run_metadata.get('timestamp_utc', '')}`",
        f"- **Pinned Step 1B Input:** `{run_metadata.get('parent_step1b_json', '')}` (sha256: `{str(run_metadata.get('parent_step1b_sha256', ''))[:12]}`)",
        f"- **Role:** `{bundle.role_title}` at `{bundle.organization}` (`{bundle.dates_display or 'unspecified'}`)",
        f"- **Role Raw Sources:** `{', '.join(bundle.role_sources)}`",
        f"- **Model Binding:** step=`{step_cfg.get('step')}` | provider=`{step_cfg.get('provider')}` | model=`{step_cfg.get('model_name')}` | reasoning=`{step_cfg.get('reasoning_effort')}`",
        f"- **Prompt Snapshot:** `prompts/role_evidence_assessor.txt` (sha256: `{str(run_metadata.get('prompt_sha256', ''))[:12]}`)",
        f"- **Bundle Size (Zero Truncation):** `{bundle.total_passages}` passages | `{bundle.total_chars}` chars | `~{bundle.estimated_tokens}` est. tokens",
        "",
        "## Inspected Source Inventory",
        f"- `{bundle.role_source_ref}` — `full_text` (`{len(bundle.context_passages)}` context, `{len(bundle.achievement_passages)}` achievement passages)",
    ]
    for asset in bundle.linked_assets:
        lines.append(
            f"- `{asset.source_ref}` (`{asset.asset_kind}`) — `{asset.inspection_depth}` | "
            f"status=`{asset.delivery_status or 'n/a'}` | attribution=`{asset.candidate_attribution or 'n/a'}` | "
            f"passages=`{len(asset.passages)}`"
        )
    if bundle.excluded_narrative_sections:
        lines.append(f"- *Excluded non-factual sections:* `{', '.join(bundle.excluded_narrative_sections)}`")

    notices = _collect_review_notices(output, bundle)
    if notices:
        lines.extend(["", "## Review Notices"])
        lines.extend(f"- {notice}" for notice in notices)

    counts: dict[str, int] = {k: 0 for k in ("direct", "partial", "transferable", "uncertain", "unsupported")}
    for item in output.requirement_assessments:
        counts[item.overall_match_type] = counts.get(item.overall_match_type, 0) + 1

    lines.extend(
        [
            "",
            "## Requirement Assessment Summary",
            f"**Counts ({len(output.requirement_assessments)} total):** "
            + " | ".join(f"`{k}`: {v}" for k, v in counts.items()),
            "",
            "| Req ID | Stated Level | Priority | Match Logic | Overall Match | Supporting | Context | Matched Alternatives |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    req_by_id = {req.id: req for req in verified_requirements}
    for item in output.requirement_assessments:
        req = req_by_id[item.requirement_id]
        alts = ", ".join(item.matched_alternatives) if item.matched_alternatives else "-"
        lines.append(
            f"| `{item.requirement_id}` | `{req.stated_requirement_level}` | `{req.priority}` | "
            f"`{req.match_logic}` | **`{item.overall_match_type}`** | {len(item.supporting_evidence)} | "
            f"{len(item.context_evidence)} | {alts} |"
        )

    passages_by_id = bundle.all_passages_by_id()
    supported_items = [x for x in output.requirement_assessments if x.overall_match_type != "unsupported"]
    unsupported_items = [x for x in output.requirement_assessments if x.overall_match_type == "unsupported"]

    lines.extend(["", "## Supported & Uncertain Requirements (Detailed Verbatim Evidence)", ""])
    if not supported_items:
        lines.append("*(None in this role bundle.)*\n")
    for item in supported_items:
        lines.extend(_render_requirement_detail(item, req_by_id[item.requirement_id], passages_by_id))

    lines.extend(["## Unsupported Requirements (Scoped to Inspected Material in This Role Bundle)", ""])
    if not unsupported_items:
        lines.append("*(None in this role bundle.)*\n")
    for item in unsupported_items:
        lines.extend(_render_requirement_detail(item, req_by_id[item.requirement_id], passages_by_id))

    lines.extend(["## Bundle Context Notes", ""])
    if output.bundle_context_notes:
        lines.extend(f"- {note}" for note in output.bundle_context_notes)
    else:
        lines.append("*(None.)*")

    return "\n".join(lines).rstrip() + "\n"


def render_failed_feasibility_markdown(record: Stage2FailedFeasibilityRecord) -> str:
    """Render a diagnostic Markdown report when a Stage 2A call fails (context limit or model/validation error)."""
    lines = [
        f"# Stage 2A Failed Run / Feasibility Telemetry — `{record.role_slug}`",
        "",
        f"- **Failure Kind:** `{record.failure_kind}`",
        f"- **Timestamp (UTC):** `{record.timestamp_utc}`",
        f"- **Error Type:** `{record.error_type}`",
        f"- **Error Message:** {record.error_message}",
        f"- **Step Config:** `{record.step_config}`",
        f"- **Bundle Totals (Zero Silent Truncation):** `{record.total_passages}` passages | `{record.total_chars}` chars | `~{record.estimated_tokens}` est. tokens",
        "",
        "## Per-Source Character Breakdown",
        "",
        "| Source File | Characters |",
        "| --- | --- |",
    ]
    for src, count in sorted(record.source_char_breakdown.items(), key=lambda kv: kv[1], reverse=True):
        lines.append(f"| `{src}` | {count} |")
    return "\n".join(lines).rstrip() + "\n"
