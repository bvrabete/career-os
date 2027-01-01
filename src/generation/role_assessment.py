"""Stage 2A single-role evidence assessor, prompt formatter, and strict deterministic handoff validator."""

from hashlib import sha256
from pathlib import Path
import re
from typing import Any, Literal

from langchain_core.messages import HumanMessage

from generation.formatting import invoke_structured_llm, load_prompt
from generation.state import JobRequirement
from kb_config import get_model_for_step, get_step_config_summary
from schemas.assessment_models import (
    AssessmentSourcePassage,
    EvidenceAssessmentLink,
    LLMEvidenceAssessmentLink,
    LLMRoleAssessmentOutput,
    RequirementClauseCoverage,
    RoleAssessmentInputBundle,
    RoleAssessmentOutput,
    RoleRequirementAssessment,
)

ASSESSOR_STEP_NAME = "REQUIREMENT_MAPPING"
ASSESSOR_PROMPT_FILE = "role_evidence_assessor.txt"
_PROMPT_REF_TOKEN_RE = re.compile(r"\b(P\d{3,})\b")

_CONTEXT_LIMIT_MARKERS = (
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "too many tokens",
    "prompt is too long",
    "token limit",
)


def get_assessor_prompt_path() -> Path:
    """Return the absolute path to the externalized Stage 2A assessor prompt file."""
    return Path(__file__).resolve().parent.parent / "prompts" / "cv_gen" / ASSESSOR_PROMPT_FILE


def get_assessor_prompt_text_and_hash() -> tuple[str, str]:
    """Return (verbatim prompt text, lowercase sha256 hex digest)."""
    text = load_prompt(ASSESSOR_PROMPT_FILE)
    return text, sha256(text.encode("utf-8")).hexdigest()


def classify_failure_kind(exc: BaseException) -> Literal["context_limit", "model_or_validation_error"]:
    """Classify an exception chain as context_limit vs. model_or_validation_error."""
    cur: BaseException | None = exc
    while cur is not None:
        msg = str(cur).lower()
        if any(marker in msg for marker in _CONTEXT_LIMIT_MARKERS):
            return "context_limit"
        cur = cur.__cause__ or cur.__context__
    return "model_or_validation_error"


def _format_job_context(job_context: dict[str, Any]) -> str:
    lines = [
        f"Target Role: {job_context.get('target_role') or 'unspecified'}",
        f"Target Employer: {job_context.get('target_employer_name') or 'unspecified'}",
        f"Job Family: {job_context.get('job_family') or 'unspecified'}",
        f"Industry Domain: {job_context.get('industry_domain') or 'unspecified'}",
        f"Career Stream / Level: {job_context.get('career_stream') or 'unspecified'} / "
        f"{job_context.get('career_level') or 'unspecified'}",
    ]
    persona = str(job_context.get("target_persona") or "").strip()
    if persona:
        lines.append(f"Target Persona: {persona}")
    return "\n".join(lines)


def _format_requirements(requirements: list[JobRequirement]) -> str:
    lines: list[str] = []
    for req in requirements:
        alt_part = f" | alternatives={req.alternatives}" if req.alternatives else ""
        caveat_part = f" | caveat={req.caveat}" if req.caveat else ""
        own_part = f" | required_ownership={req.required_ownership}" if req.required_ownership else ""
        lines.append(
            f"- [{req.id}] stated={req.stated_requirement_level} | priority={req.priority} "
            f"| weight={req.weight} | match_logic={req.match_logic}{alt_part}{caveat_part}{own_part}\n"
            f"  Text: {req.text}\n"
            f"  Source Quote: {req.source_text}"
        )
    return "\n".join(lines)


def build_prompt_ref_maps(
    bundle: RoleAssessmentInputBundle,
) -> tuple[dict[str, str], dict[str, AssessmentSourcePassage]]:
    """Build deterministic short prompt refs (P001..PN) mapped to canonical SHA-256 passages."""
    all_passages = bundle.all_passages()
    width = max(3, len(str(len(all_passages))))
    id_to_ref: dict[str, str] = {}
    ref_to_passage: dict[str, AssessmentSourcePassage] = {}
    for idx, passage in enumerate(all_passages, start=1):
        ref = f"P{idx:0{width}d}"
        id_to_ref[passage.passage_id] = ref
        ref_to_passage[ref] = passage
        ref_to_passage[passage.passage_id] = passage
    return id_to_ref, ref_to_passage


def _format_passage_line(p: AssessmentSourcePassage, prompt_ref: str) -> str:
    attrs: list[str] = [
        f'id="{prompt_ref}"',
        f'source_ref="{p.source_ref}"',
        f'kind="{p.source_kind}"',
        f'role_membership="{p.role_membership}"',
        f'section="{" > ".join(p.section_path)}"',
    ]
    if len(p.source_role_slugs) > 1:
        roles_str = ",".join(p.passage_role_slugs) if p.passage_role_slugs else "unknown"
        attrs.append(f'passage_roles="{roles_str}"')
    if p.passage_delivery_status:
        attrs.append(f'status="{p.passage_delivery_status}"')
    if p.asset_candidate_attribution:
        attrs.append(f'asset_attribution="{p.asset_candidate_attribution}"')
    if p.passage_attribution:
        attrs.append(f'item_attribution="{p.passage_attribution}"')
    if p.source_files:
        attrs.append(f'raw_sources="{", ".join(p.source_files)}"')
    return f"<passage {' '.join(attrs)}>\n{p.verbatim_text}\n</passage>"


def _format_role_bundle(bundle: RoleAssessmentInputBundle, id_to_ref: dict[str, str]) -> str:
    lines = [
        f"Role Slug: {bundle.role_slug}",
        f"Role Title: {bundle.role_title}",
        f"Organization: {bundle.organization}",
        f"Location: {bundle.location or 'unspecified'}",
        f"Dates: {bundle.dates_display or 'unspecified'}",
        f"Employment Type: {bundle.employment_type}",
        f"Scope: {bundle.scope}",
        f"Role Raw Sources: {', '.join(bundle.role_sources)}",
        "",
        "--- ROLE CONTEXT PASSAGES ---",
    ]
    if bundle.context_passages:
        lines.append("\n\n".join(_format_passage_line(p, id_to_ref[p.passage_id]) for p in bundle.context_passages))
    else:
        lines.append("(none)")

    lines.append("")
    lines.append("--- ROLE ACHIEVEMENT PASSAGES ---")
    if bundle.achievement_passages:
        lines.append(
            "\n\n".join(_format_passage_line(p, id_to_ref[p.passage_id]) for p in bundle.achievement_passages)
        )
    else:
        lines.append("(none)")

    lines.append("")
    lines.append(f"--- LINKED ASSETS ({len(bundle.linked_assets)}) ---")
    if not bundle.linked_assets:
        lines.append("(none)")
    for asset in bundle.linked_assets:
        lines.append(
            f"\n[ASSET: {asset.asset_kind} | slug={asset.slug} | depth={asset.inspection_depth} | "
            f"status={asset.delivery_status or 'n/a'} | attribution={asset.candidate_attribution or 'n/a'} | "
            f"dates={asset.dates_display or 'n/a'} | related_experiences={asset.related_experiences}]"
        )
        if asset.status_notes:
            lines.append(f"  Status Notes: {asset.status_notes}")
        if asset.attribution_notes:
            lines.append(f"  Attribution Notes: {asset.attribution_notes}")
        if asset.passages:
            lines.append("\n\n".join(_format_passage_line(p, id_to_ref[p.passage_id]) for p in asset.passages))
    return "\n".join(lines)


def format_role_assessment_prompt(
    job_context: dict[str, Any],
    verified_requirements: list[JobRequirement],
    bundle: RoleAssessmentInputBundle,
) -> str:
    """Assemble the complete, untruncated Stage 2A assessment prompt using compact passage refs."""
    template = load_prompt(ASSESSOR_PROMPT_FILE)
    id_to_ref, _ = build_prompt_ref_maps(bundle)
    return (
        template.replace("{JOB_CONTEXT}", _format_job_context(job_context))
        .replace("{REQUIREMENTS_TEXT}", _format_requirements(verified_requirements))
        .replace("{ROLE_BUNDLE_TEXT}", _format_role_bundle(bundle, id_to_ref))
        .replace("{ROLE_SLUG}", bundle.role_slug)
    )


def _strip_markdown_inline_markers(text: str) -> str:
    return re.sub(r"\*\*|\*|`|__", "", text)


def _normalize_excerpt_text(text: str) -> str:
    cleaned = " ".join(text.split()).strip()
    cleaned = cleaned.strip("\"'`")
    while cleaned.startswith("...") or cleaned.startswith("…"):
        cleaned = cleaned.lstrip(".…").strip()
    while cleaned.endswith("...") or cleaned.endswith("…"):
        cleaned = cleaned.rstrip(".…").strip()
    return " ".join(_strip_markdown_inline_markers(cleaned).split())


def _verify_quoted_excerpt(link: EvidenceAssessmentLink, passage: AssessmentSourcePassage, req_id: str) -> None:
    excerpt_norm = _normalize_excerpt_text(link.quoted_excerpt)
    if len(excerpt_norm) < 3:
        raise ValueError(
            f"Requirement '{req_id}' passage '{link.passage_id}' quoted_excerpt is too short: '{link.quoted_excerpt}'."
        )
    passage_norm = " ".join(_strip_markdown_inline_markers(passage.verbatim_text).split())
    if excerpt_norm.lower() not in passage_norm.lower():
        raise ValueError(
            f"Requirement '{req_id}' passage '{link.passage_id}' ({passage.source_ref}) quoted_excerpt "
            f"not found verbatim in cited passage: '{link.quoted_excerpt}'."
        )


def _validate_link_against_passage(
    link: EvidenceAssessmentLink,
    passages_by_id: dict[str, AssessmentSourcePassage],
    bundle_role_slug: str,
    allowed_alternatives_lower: dict[str, str],
    req_id: str,
) -> None:
    passage = passages_by_id.get(link.passage_id)
    if passage is None:
        raise ValueError(f"Requirement '{req_id}' cites unknown passage_id '{link.passage_id}'.")
    if link.source_ref != passage.source_ref:
        raise ValueError(
            f"Requirement '{req_id}' passage '{link.passage_id}' source_ref mismatch: "
            f"got '{link.source_ref}', expected '{passage.source_ref}'."
        )
    if passage.bundle_role_slug != bundle_role_slug:
        raise ValueError(
            f"Requirement '{req_id}' cites passage '{link.passage_id}' belonging to role "
            f"'{passage.bundle_role_slug}', not '{bundle_role_slug}'."
        )
    _verify_quoted_excerpt(link, passage, req_id)

    if link.evidence_role == "candidate_action" and passage.role_membership != "current_role":
        raise ValueError(
            f"Requirement '{req_id}' illegally cites passage '{link.passage_id}' ({passage.source_ref}) "
            f"with role_membership='{passage.role_membership}' (roles={passage.passage_role_slugs}) "
            f"as candidate_action for '{bundle_role_slug}'; non-current-role passages may only be context_evidence."
        )

    is_system_only = (
        passage.asset_candidate_attribution == "system_context_only"
        or passage.passage_attribution == "partner_or_external"
    )
    if is_system_only and (
        link.evidence_role == "candidate_action"
        or link.attribution_status in ("candidate_personal", "shared_or_team")
    ):
        raise ValueError(
            f"Requirement '{req_id}' illegally cites system_context_only/partner passage "
            f"'{link.passage_id}' as '{link.evidence_role}' / '{link.attribution_status}'."
        )

    is_unknown_attr = (
        passage.asset_candidate_attribution == "unknown" or passage.passage_attribution == "unknown"
    )
    if is_unknown_attr and (
        link.evidence_role == "candidate_action"
        or link.attribution_status in ("candidate_personal", "shared_or_team")
    ):
        raise ValueError(
            f"Requirement '{req_id}' illegally upgrades unknown-attribution passage "
            f"'{link.passage_id}' to '{link.evidence_role}' / '{link.attribution_status}'."
        )

    if allowed_alternatives_lower:
        for alt in link.matched_alternatives:
            if alt.strip().lower() not in allowed_alternatives_lower:
                raise ValueError(
                    f"Requirement '{req_id}' cites invented alternative '{alt}' not in "
                    f"requirement alternatives {list(allowed_alternatives_lower.values())}."
                )
    elif link.matched_alternatives:
        raise ValueError(
            f"Requirement '{req_id}' defines no alternatives but link '{link.passage_id}' "
            f"returned matched_alternatives={link.matched_alternatives}."
        )


def _validate_single_requirement_assessment(
    assessment: RoleRequirementAssessment,
    req: JobRequirement,
    passages_by_id: dict[str, AssessmentSourcePassage],
    bundle_role_slug: str,
    card_only_slugs: set[str],
) -> None:
    allowed_alts = {alt.strip().lower(): alt for alt in req.alternatives if alt.strip()}
    for link in [*assessment.supporting_evidence, *assessment.context_evidence]:
        _validate_link_against_passage(link, passages_by_id, bundle_role_slug, allowed_alts, req.id)

    for alt in assessment.matched_alternatives:
        if not allowed_alts or alt.strip().lower() not in allowed_alts:
            raise ValueError(
                f"Requirement '{req.id}' assessment matched_alternatives contains invalid value '{alt}'."
            )

    union_from_links = {alt.strip().lower() for link in assessment.supporting_evidence for alt in link.matched_alternatives}
    req_alts_lower = {alt.strip().lower() for alt in assessment.matched_alternatives}
    if req_alts_lower != union_from_links:
        raise ValueError(
            f"Requirement '{req.id}' matched_alternatives ({sorted(req_alts_lower)}) does not match "
            f"the union of supporting_evidence matched_alternatives ({sorted(union_from_links)})."
        )

    for slug in assessment.recommended_drilldown_assets:
        if slug not in card_only_slugs:
            raise ValueError(
                f"Requirement '{req.id}' recommends drilldown asset '{slug}', which is not a "
                f"context_card_only asset in bundle (available: {sorted(card_only_slugs)})."
            )

    if (
        req.match_logic == "all"
        and assessment.overall_match_type == "direct"
        and not any(clause.required_for_direct for clause in assessment.clause_assessments)
    ):
        raise ValueError(
            f"Requirement '{req.id}' (match_logic='all', overall_match_type='direct') must mark "
            "at least one clause with required_for_direct=True."
        )


def validate_role_assessment_output(
    output: RoleAssessmentOutput,
    bundle: RoleAssessmentInputBundle,
    verified_requirements: list[JobRequirement],
) -> RoleAssessmentOutput:
    """Deterministically enforce structural reference, ownership, coverage, and attribution invariants.

    Note: Passing deterministic checks verifies structural reference integrity only; it does NOT
    prove semantic entailment or factual truth, which require human review against cited passages.
    """
    if output.role_slug != bundle.role_slug:
        raise ValueError(
            f"Assessment role_slug '{output.role_slug}' does not match bundle role_slug '{bundle.role_slug}'."
        )
    if not verified_requirements:
        raise ValueError("Cannot validate role assessment against an empty verified_requirements list.")

    req_by_id = {req.id: req for req in verified_requirements}
    seen_ids: set[str] = set()
    for item in output.requirement_assessments:
        if item.requirement_id not in req_by_id:
            raise ValueError(f"Assessment contains unknown requirement_id '{item.requirement_id}'.")
        if item.requirement_id in seen_ids:
            raise ValueError(f"Assessment contains duplicate requirement_id '{item.requirement_id}'.")
        seen_ids.add(item.requirement_id)

    missing_ids = [req.id for req in verified_requirements if req.id not in seen_ids]
    if missing_ids:
        raise ValueError(f"Assessment omitted verified requirement(s): {missing_ids}.")

    passages_by_id = bundle.all_passages_by_id()
    card_only_slugs = {a.slug for a in bundle.linked_assets if a.inspection_depth == "context_card_only"}
    for item in output.requirement_assessments:
        _validate_single_requirement_assessment(
            item, req_by_id[item.requirement_id], passages_by_id, bundle.role_slug, card_only_slugs
        )
    return output


def _scrub_prompt_refs(
    text: str | None,
    ref_to_passage: dict[str, AssessmentSourcePassage],
) -> str | None:
    """Replace any stray ephemeral prompt labels (P001..PN) in prose with canonical source_ref spans."""
    if text is None:
        return None

    def _replace(match: re.Match[str]) -> str:
        tok = match.group(1)
        passage = ref_to_passage.get(tok)
        return passage.source_ref if passage is not None else tok

    return _PROMPT_REF_TOKEN_RE.sub(_replace, text)


def _hydrate_llm_link(
    raw_link: LLMEvidenceAssessmentLink | EvidenceAssessmentLink,
    ref_to_passage: dict[str, AssessmentSourcePassage],
    req_id: str,
) -> EvidenceAssessmentLink:
    """Resolve prompt ref (or canonical passage_id) against the bundle and attach exact passage_id & source_ref."""
    key = raw_link.passage_id.strip().strip("[]")
    passage = ref_to_passage.get(key)
    if passage is None:
        raise ValueError(f"Requirement '{req_id}' cites unknown passage_id '{raw_link.passage_id}'.")
    if isinstance(raw_link, EvidenceAssessmentLink):
        return raw_link
    return EvidenceAssessmentLink(
        passage_id=passage.passage_id,
        source_ref=passage.source_ref,
        quoted_excerpt=raw_link.quoted_excerpt.strip(),
        evidence_role=raw_link.evidence_role,
        attribution_status=raw_link.attribution_status,
        passage_support_type=raw_link.passage_support_type,
        matched_alternatives=list(raw_link.matched_alternatives),
        candidate_contribution=_scrub_prompt_refs(raw_link.candidate_contribution, ref_to_passage),
        supported_scope=_scrub_prompt_refs(raw_link.supported_scope, ref_to_passage) or raw_link.supported_scope,
        attribution_or_status_notes=_scrub_prompt_refs(raw_link.attribution_or_status_notes, ref_to_passage),
    )


def hydrate_llm_assessment_output(
    raw_output: LLMRoleAssessmentOutput | RoleAssessmentOutput,
    bundle: RoleAssessmentInputBundle,
) -> RoleAssessmentOutput:
    """Hydrate canonical SHA-256 passage_id, exact source_ref strings, and scrubbed prose onto LLM output."""
    if isinstance(raw_output, RoleAssessmentOutput):
        return raw_output
    _, ref_to_passage = build_prompt_ref_maps(bundle)
    hydrated_reqs = [
        RoleRequirementAssessment(
            requirement_id=item.requirement_id,
            overall_match_type=item.overall_match_type,
            matched_alternatives=list(item.matched_alternatives),
            clause_assessments=[
                RequirementClauseCoverage(
                    clause=_scrub_prompt_refs(c.clause, ref_to_passage) or c.clause,
                    required_for_direct=c.required_for_direct,
                    status=c.status,
                    notes=_scrub_prompt_refs(c.notes, ref_to_passage),
                )
                for c in item.clause_assessments
            ],
            supporting_evidence=[
                _hydrate_llm_link(lnk, ref_to_passage, item.requirement_id) for lnk in item.supporting_evidence
            ],
            context_evidence=[
                _hydrate_llm_link(lnk, ref_to_passage, item.requirement_id) for lnk in item.context_evidence
            ],
            assessment_summary=_scrub_prompt_refs(item.assessment_summary, ref_to_passage) or item.assessment_summary,
            not_established_in_inspected_material=_scrub_prompt_refs(
                item.not_established_in_inspected_material, ref_to_passage
            ),
            status_or_attribution_caveats=_scrub_prompt_refs(item.status_or_attribution_caveats, ref_to_passage),
            recommended_drilldown_assets=list(item.recommended_drilldown_assets),
        )
        for item in raw_output.requirement_assessments
    ]
    return RoleAssessmentOutput(
        role_slug=raw_output.role_slug,
        requirement_assessments=hydrated_reqs,
        bundle_context_notes=[
            _scrub_prompt_refs(note, ref_to_passage) or note for note in raw_output.bundle_context_notes
        ],
    )


def assess_single_role(
    bundle: RoleAssessmentInputBundle,
    verified_requirements: list[JobRequirement],
    job_context: dict[str, Any],
    llm: Any = None,
) -> tuple[RoleAssessmentOutput, dict[str, Any]]:
    """Invoke the configured REQUIREMENT_MAPPING model once, hydrate source_refs, and validate the handoff."""
    if not verified_requirements:
        raise ValueError("Stage 2A requires at least one verified eligible Step 1B requirement.")
    step_summary = get_step_config_summary(ASSESSOR_STEP_NAME) if llm is None else {
        "step": ASSESSOR_STEP_NAME,
        "provider": "injected_test_double",
        "model_name": type(llm).__name__,
        "reasoning_effort": None,
        "config_file": None,
    }
    model = llm if llm is not None else get_model_for_step(ASSESSOR_STEP_NAME, format="json")
    prompt = format_role_assessment_prompt(job_context, verified_requirements, bundle)
    raw_output = invoke_structured_llm(model, LLMRoleAssessmentOutput, [HumanMessage(content=prompt)])
    hydrated = hydrate_llm_assessment_output(raw_output, bundle)
    validated = validate_role_assessment_output(hydrated, bundle, verified_requirements)
    return validated, step_summary
