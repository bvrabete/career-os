"""Stage 1 single-responsibility nodes: job_analyzer and requirement_extractor."""

from datetime import datetime, timezone
import hashlib
import logging
from typing import Any

from langchain_core.messages import HumanMessage

from generation.formatting import invoke_structured_llm
from generation.helpers import (
    _resolve_target_employer_slug,
    _slugify_org_name,
    llm_text,
    load_prompt,
    robust_json_loads,
)
from generation.state import CVPipelineState, EligibilityConstraint, JobRequirement
from kb_config import get_model_for_step, get_step_config_summary
from schemas.analysis_models import JobAnalysis, RequirementMapperOutput, SourceQuoteStatus, StatedJobFacts

logger = logging.getLogger(__name__)

ANALYZER_PROMPT_FILE = "analyzer.txt"
REQUIREMENT_PROMPT_FILE = "requirement_mapper.txt"
STEP_ANALYSIS = "ANALYSIS"
STEP_REQUIREMENT_EXTRACTION = "REQUIREMENT_EXTRACTION"

_UNICODE_PUNCT_TRANS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)


def _prompt_sha256(text: str) -> str:
    """Return hex SHA-256 digest of a prompt template."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _build_step_metadata(step_name: str, prompt_file: str, prompt_text: str) -> dict[str, Any]:
    """Capture configured model/provider/reasoning settings and prompt identity for a Stage 1 LLM call."""
    summary = get_step_config_summary(step_name)
    return {
        **summary,
        "prompt_file": prompt_file,
        "prompt_sha256": _prompt_sha256(prompt_text),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _sanitize_stated_employer_slug(stated: StatedJobFacts) -> StatedJobFacts:
    """Keep stated.target_organization_slug strictly truthful to stated.target_employer_name (never agency/placeholder)."""
    if stated.posting_organization_type == "generic_profile" or not stated.target_employer_name:
        if stated.target_organization_slug is not None:
            return stated.model_copy(update={"target_organization_slug": None})
        return stated

    agency_slug = _slugify_org_name(stated.recruitment_agency_name) if stated.recruitment_agency_name else ""
    employer_slug = _slugify_org_name(stated.target_employer_name)
    if (
        stated.posting_organization_type == "recruitment_agency"
        and agency_slug
        and stated.target_organization_slug == agency_slug
    ):
        return stated.model_copy(update={"target_organization_slug": employer_slug or None})
    return stated


def _compute_archive_organization_slug(stated: StatedJobFacts) -> str:
    """Deterministically compute archive/dossier slug: employer -> agency -> 'generic' -> 'confidential-employer'."""
    _org_type, _agency, _employer, archive_slug = _resolve_target_employer_slug(stated.model_dump())
    return archive_slug


def _project_flat_analysis_fields(jd: str, analysis: JobAnalysis) -> dict[str, Any]:
    """Project read-only flat state keys from authoritative JobAnalysis for downstream Stage 2-5 compatibility."""
    stated = analysis.stated
    inferred = analysis.inferred
    archive_slug = _compute_archive_organization_slug(stated)
    return {
        "job_description": jd,
        "target_persona": inferred.persona,
        "primary_keywords": list(inferred.keywords),
        "target_locations": list(stated.locations),
        "cv_expectations": inferred.expectations or "",
        "posting_organization_type": stated.posting_organization_type,
        "recruitment_agency_name": stated.recruitment_agency_name or "",
        "target_employer_name": stated.target_employer_name or "",
        "unnamed_employer_descriptor": stated.unnamed_employer_descriptor,
        "archive_organization_slug": archive_slug,
        "target_organization_slug": archive_slug,
        "target_role": stated.target_role,
        "career_stream": inferred.career_stream,
        "career_level": inferred.career_level,
        "work_mode": stated.work_mode,
        "employment_contract": stated.employment_contract,
        "host_country": stated.host_country,
        "job_family": inferred.job_family or "",
        "industry_domain": inferred.industry_domain or "",
        "employer_archetype": inferred.employer_archetype,
    }


def node_job_analyzer(state: CVPipelineState) -> dict[str, Any]:
    """Stage 1 Step 1: Pure JD interpretation separating stated facts from model interpretations."""
    logger.info("--- STAGE 1A: JOB ANALYZER ---")
    jd = str(state.get("job_description") or state.get("job_description_raw") or "")
    if not jd.strip():
        raise ValueError("Job analyzer requires a non-empty job_description.")

    analyzer_template = load_prompt(ANALYZER_PROMPT_FILE)
    prompt = analyzer_template.replace("{JOB_DESCRIPTION}", jd)
    llm = get_model_for_step(STEP_ANALYSIS, format="json")
    response = llm.invoke([HumanMessage(content=prompt)])
    content = llm_text(response.content)

    try:
        raw_data = robust_json_loads(content)
        analysis = JobAnalysis.model_validate(raw_data)
    except Exception as exc:
        raise ValueError("Job analyzer output failed strict JobAnalysis validation.") from exc

    sanitized_stated = _sanitize_stated_employer_slug(analysis.stated)
    analysis = analysis.model_copy(update={"stated": sanitized_stated})

    run_meta = dict(state.get("stage1_run_metadata") or {})
    run_meta["job_analyzer"] = _build_step_metadata(STEP_ANALYSIS, ANALYZER_PROMPT_FILE, analyzer_template)

    return {
        **_project_flat_analysis_fields(jd, analysis),
        "job_analysis": analysis.model_dump(),
        "stage1_run_metadata": run_meta,
    }


def extract_requirements_and_eligibility_from_jd(
    jd: str, job_analysis_context: str = ""
) -> tuple[list[JobRequirement], list[EligibilityConstraint]]:
    """Extract strict, typed, traceable career requirements and separate eligibility/logistics constraints."""
    if not jd or not jd.strip():
        return [], []

    try:
        llm = get_model_for_step(STEP_REQUIREMENT_EXTRACTION, format="json")
        prompt_tmpl = load_prompt(REQUIREMENT_PROMPT_FILE)
        prompt = (
            prompt_tmpl.replace("{JOB_DESCRIPTION}", jd)
            .replace("{JOB_ANALYSIS_CONTEXT}", job_analysis_context)
            .replace("{TARGET_PERSONA}", job_analysis_context)
        )
        parsed: RequirementMapperOutput = invoke_structured_llm(
            llm, RequirementMapperOutput, [HumanMessage(content=prompt)]
        )
        requirements: list[JobRequirement] = []
        for index, r in enumerate(parsed.requirements, start=1):
            text = r.text.strip()
            if not text:
                continue
            requirements.append(
                JobRequirement(
                    id=r.id or f"req-{index}",
                    text=text,
                    category=r.category,
                    stated_requirement_level=r.stated_requirement_level,
                    source_section=r.source_section,
                    employer_label_text=r.employer_label_text,
                    priority=r.priority,
                    weight=r.weight,
                    match_logic=r.match_logic,
                    alternatives=list(r.alternatives),
                    caveat=r.caveat,
                    required_ownership=r.required_ownership,
                    importance_rationale=r.importance_rationale,
                    keywords=r.keywords,
                    source_text=r.source_text,
                    additional_source_texts=list(r.additional_source_texts),
                )
            )
        constraints: list[EligibilityConstraint] = [
            EligibilityConstraint(
                id=c.id or f"elig-{idx}",
                constraint_type=c.constraint_type,
                text=c.text.strip(),
                stated_requirement_level=c.stated_requirement_level,
                source_section=c.source_section,
                employer_label_text=c.employer_label_text,
                source_text=c.source_text,
            )
            for idx, c in enumerate(parsed.eligibility_constraints, start=1)
            if c.text.strip()
        ]
        if requirements:
            return requirements, constraints
        raise ValueError("Requirement extraction returned no requirements for a nonempty job description")
    except Exception as exc:
        raise RuntimeError("Requirement extraction failed") from exc


def extract_requirements_from_jd(jd: str, job_analysis_context: str = "") -> list[JobRequirement]:
    """Extract strict, typed, traceable requirement records from a target job description."""
    requirements, _constraints = extract_requirements_and_eligibility_from_jd(jd, job_analysis_context)
    return requirements


def _normalize_trace_text(text: str) -> str:
    """Normalize whitespace, smart punctuation, and case for quote/heading/label presence checks."""
    ascii_punct = text.translate(_UNICODE_PUNCT_TRANS)
    return " ".join(ascii_punct.split()).casefold()


def _check_single_quote(jd_text: str, jd_norm: str, raw_quote: str) -> SourceQuoteStatus:
    """Return exact_match, normalized_match, or unmatched_quote for one verbatim passage."""
    quote = raw_quote.strip()
    if quote and quote in jd_text:
        return "exact_match"
    if quote and _normalize_trace_text(quote) in jd_norm:
        return "normalized_match"
    return "unmatched_quote"


def _verify_item_quotes(
    jd_text: str,
    jd_norm: str,
    item: JobRequirement | EligibilityConstraint,
    label_prefix: str,
) -> list[str]:
    """Verify primary source_text plus any consolidated additional_source_texts against the input JD."""
    warnings: list[str] = []
    primary_status = _check_single_quote(jd_text, jd_norm, item.source_text)
    statuses: list[SourceQuoteStatus] = [primary_status]
    if primary_status == "unmatched_quote":
        warnings.append(f"{label_prefix} '{item.id}' source_text was not found in the input JD.")

    extra_quotes = item.additional_source_texts if isinstance(item, JobRequirement) else []
    for idx, extra_quote in enumerate(extra_quotes, start=1):
        extra_status = _check_single_quote(jd_text, jd_norm, extra_quote)
        statuses.append(extra_status)
        if extra_status == "unmatched_quote":
            warnings.append(
                f"{label_prefix} '{item.id}' additional_source_texts[{idx}] was not found in the input JD."
            )

    if "unmatched_quote" in statuses:
        item.source_quote_verified = False
        item.source_quote_status = "unmatched_quote"
    elif "normalized_match" in statuses:
        item.source_quote_verified = True
        item.source_quote_status = "normalized_match"
    else:
        item.source_quote_verified = True
        item.source_quote_status = "exact_match"
    return warnings


def _verify_traceable_item(
    jd_text: str,
    jd_norm: str,
    item: JobRequirement | EligibilityConstraint,
    label_prefix: str,
) -> list[str]:
    """Check presence of all source quotes, section heading, and employer label in the input JD."""
    warnings = _verify_item_quotes(jd_text, jd_norm, item, label_prefix)

    if item.source_section is not None:
        item.source_section_verified = _normalize_trace_text(item.source_section) in jd_norm
        if not item.source_section_verified:
            warnings.append(
                f"{label_prefix} '{item.id}' source_section '{item.source_section}' was not found in JD."
            )
    else:
        item.source_section_verified = None

    if item.employer_label_text is not None:
        item.employer_label_verified = _normalize_trace_text(item.employer_label_text) in jd_norm
        if not item.employer_label_verified:
            warnings.append(
                f"{label_prefix} '{item.id}' employer_label_text '{item.employer_label_text}' was not found in JD."
            )
    else:
        item.employer_label_verified = None

    if isinstance(item, JobRequirement):
        item.eligible_for_selection = item.source_quote_verified
    return warnings


def verify_requirement_traceability(jd_text: str, requirements: list[JobRequirement]) -> list[str]:
    """Verify presence of quoted passages, section headings, and employer labels against the exact input JD."""
    jd_norm = _normalize_trace_text(jd_text)
    warnings: list[str] = []
    for req in requirements:
        warnings.extend(_verify_traceable_item(jd_text, jd_norm, req, "Requirement"))
    return warnings


def verify_eligibility_traceability(jd_text: str, constraints: list[EligibilityConstraint]) -> list[str]:
    """Verify verbatim quote, heading, and label presence for extracted eligibility/logistics constraints."""
    jd_norm = _normalize_trace_text(jd_text)
    warnings: list[str] = []
    for constraint in constraints:
        warnings.extend(_verify_traceable_item(jd_text, jd_norm, constraint, "Eligibility constraint"))
    return warnings


def _format_job_analysis_context(analysis: JobAnalysis) -> str:
    """Build concise non-strategy framing text from JobAnalysis for requirement extraction."""
    stated = analysis.stated
    inferred = analysis.inferred
    leadership = inferred.leadership
    lines = [
        f"Target Role: {stated.target_role}",
        f"Posting Type: {stated.posting_organization_type}",
        f"Career Stream / Level: {inferred.career_stream} / {inferred.career_level}",
        (
            f"Leadership Assessment: has_direct_reports={leadership.has_direct_reports}; "
            f"role_balance={leadership.role_balance}; {leadership.assessment_summary}"
        ),
        f"Job Family / Industry: {inferred.job_family or 'unspecified'} / {inferred.industry_domain or 'unspecified'}",
        f"Persona: {inferred.persona}",
    ]
    if stated.unnamed_employer_descriptor:
        lines.append(f"Unnamed Employer Context: {stated.unnamed_employer_descriptor}")
    return "\n".join(lines)


def node_requirement_extractor(state: CVPipelineState) -> dict[str, Any]:
    """Stage 1 Step 2: Extract traceable JD requirements and eligibility constraints with quote checks."""
    logger.info("--- STAGE 1B: REQUIREMENT EXTRACTOR ---")
    jd = str(state.get("job_description") or state.get("job_description_raw") or "")
    if not jd.strip():
        raise ValueError("Requirement extractor requires a non-empty job_description.")

    raw_analysis = state.get("job_analysis")
    if not raw_analysis:
        raise ValueError("Requirement extractor requires job_analysis from job_analyzer.")
    analysis = JobAnalysis.model_validate(raw_analysis)

    prompt_template = load_prompt(REQUIREMENT_PROMPT_FILE)
    analysis_context = _format_job_analysis_context(analysis)
    req_models, elig_models = extract_requirements_and_eligibility_from_jd(jd, analysis_context)
    warnings = verify_requirement_traceability(jd, req_models)
    warnings.extend(verify_eligibility_traceability(jd, elig_models))

    req_dicts = [req.model_dump() for req in req_models]
    elig_dicts = [c.model_dump() for c in elig_models]
    excluded_dicts = [req.model_dump() for req in req_models if not req.eligible_for_selection]

    run_meta = dict(state.get("stage1_run_metadata") or {})
    run_meta["requirement_extractor"] = _build_step_metadata(
        STEP_REQUIREMENT_EXTRACTION, REQUIREMENT_PROMPT_FILE, prompt_template
    )

    return {
        "requirements": req_dicts,
        "eligibility_constraints": elig_dicts,
        "excluded_unverified_requirements": excluded_dicts,
        "traceability_warnings": warnings,
        "stage1_run_metadata": run_meta,
    }
