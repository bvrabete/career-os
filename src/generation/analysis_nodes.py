"""Stage 1 single-responsibility nodes: job_analyzer and requirement_extractor."""

from datetime import datetime, timezone
import hashlib
import logging
from typing import Any

from langchain_core.messages import HumanMessage

from generation.formatting import invoke_structured_llm
from generation.helpers import (
    _resolve_target_employer_slug,
    llm_text,
    load_prompt,
    robust_json_loads,
)
from generation.state import CVPipelineState, JobRequirement
from kb_config import get_model_for_step, get_step_config_summary
from schemas.analysis_models import JobAnalysis, RequirementMapperOutput, StatedJobFacts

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
    """Ensure agency/confidential postings never use the agency as target_organization_slug without inventing names."""
    if stated.posting_organization_type not in {"recruitment_agency", "confidential_client"}:
        return stated
    _org_type, _agency, _employer, safe_slug = _resolve_target_employer_slug(stated.model_dump())
    return stated.model_copy(update={"target_organization_slug": safe_slug})


def _project_flat_analysis_fields(jd: str, analysis: JobAnalysis) -> dict[str, Any]:
    """Project read-only flat state keys from authoritative JobAnalysis for downstream Stage 2-5 compatibility."""
    stated = analysis.stated
    inferred = analysis.inferred
    return {
        "job_description": jd,
        "target_persona": inferred.persona,
        "primary_keywords": list(inferred.keywords),
        "target_locations": list(stated.locations),
        "cv_expectations": inferred.expectations or "",
        "posting_organization_type": stated.posting_organization_type,
        "recruitment_agency_name": stated.recruitment_agency_name or "",
        "target_employer_name": stated.target_employer_name or "",
        "target_organization_slug": stated.target_organization_slug or "unknown-company",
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


def extract_requirements_from_jd(jd: str, job_analysis_context: str = "") -> list[JobRequirement]:
    """Extract strict, typed, traceable requirement records from a target job description."""
    if not jd or not jd.strip():
        return []

    try:
        llm = get_model_for_step(STEP_REQUIREMENT_EXTRACTION, format="json")
        prompt_tmpl = load_prompt(REQUIREMENT_PROMPT_FILE)
        prompt = (
            prompt_tmpl.replace("{JOB_DESCRIPTION}", jd)
            .replace("{JOB_ANALYSIS_CONTEXT}", job_analysis_context)
            .replace("{TARGET_PERSONA}", job_analysis_context)
        )
        parsed_reqs: RequirementMapperOutput = invoke_structured_llm(
            llm, RequirementMapperOutput, [HumanMessage(content=prompt)]
        )
        requirements: list[JobRequirement] = []
        for index, r in enumerate(parsed_reqs.requirements, start=1):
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
                    required_ownership=r.required_ownership,
                    importance_rationale=r.importance_rationale,
                    keywords=r.keywords,
                    source_text=r.source_text,
                )
            )
        if requirements:
            return requirements
        raise ValueError("Requirement extraction returned no requirements for a nonempty job description")
    except Exception as exc:
        raise RuntimeError("Requirement extraction failed") from exc


def _normalize_trace_text(text: str) -> str:
    """Normalize whitespace, smart punctuation, and case for quote/heading/label presence checks."""
    ascii_punct = text.translate(_UNICODE_PUNCT_TRANS)
    return " ".join(ascii_punct.split()).casefold()


def _verify_single_requirement(jd_text: str, jd_norm: str, req: JobRequirement) -> list[str]:
    """Check presence of source_text, source_section, and employer_label_text in the input JD."""
    warnings: list[str] = []
    quote = req.source_text.strip()
    if quote and quote in jd_text:
        req.source_quote_verified = True
        req.source_quote_status = "exact_match"
    elif quote and _normalize_trace_text(quote) in jd_norm:
        req.source_quote_verified = True
        req.source_quote_status = "normalized_match"
    else:
        req.source_quote_verified = False
        req.source_quote_status = "unmatched_quote"
        warnings.append(f"Requirement '{req.id}' source_text was not found in the input JD.")

    if req.source_section is not None:
        req.source_section_verified = _normalize_trace_text(req.source_section) in jd_norm
        if not req.source_section_verified:
            warnings.append(f"Requirement '{req.id}' source_section '{req.source_section}' was not found in JD.")
    else:
        req.source_section_verified = None

    if req.employer_label_text is not None:
        req.employer_label_verified = _normalize_trace_text(req.employer_label_text) in jd_norm
        if not req.employer_label_verified:
            warnings.append(
                f"Requirement '{req.id}' employer_label_text '{req.employer_label_text}' was not found in JD."
            )
    else:
        req.employer_label_verified = None

    req.eligible_for_selection = req.source_quote_verified
    return warnings


def verify_requirement_traceability(jd_text: str, requirements: list[JobRequirement]) -> list[str]:
    """Verify presence of quoted passages, section headings, and employer labels against the exact input JD."""
    jd_norm = _normalize_trace_text(jd_text)
    warnings: list[str] = []
    for req in requirements:
        warnings.extend(_verify_single_requirement(jd_text, jd_norm, req))
    return warnings


def _format_job_analysis_context(analysis: JobAnalysis) -> str:
    """Build concise non-strategy framing text from JobAnalysis for requirement extraction."""
    stated = analysis.stated
    inferred = analysis.inferred
    leadership = inferred.leadership
    lines = [
        f"Target Role: {stated.target_role}",
        f"Career Stream / Level: {inferred.career_stream} / {inferred.career_level}",
        f"Leadership Assessment: has_direct_reports={leadership.has_direct_reports}; {leadership.assessment_summary}",
        f"Job Family / Industry: {inferred.job_family or 'unspecified'} / {inferred.industry_domain or 'unspecified'}",
        f"Persona: {inferred.persona}",
    ]
    if stated.stated_responsibilities:
        lines.append("Stated Responsibilities: " + "; ".join(stated.stated_responsibilities))
    return "\n".join(lines)


def node_requirement_extractor(state: CVPipelineState) -> dict[str, Any]:
    """Stage 1 Step 2: Extract traceable JD requirements and verify quote/section/label presence."""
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
    req_models = extract_requirements_from_jd(jd, analysis_context)
    warnings = verify_requirement_traceability(jd, req_models)

    req_dicts = [req.model_dump() for req in req_models]
    excluded_dicts = [req.model_dump() for req in req_models if not req.eligible_for_selection]

    run_meta = dict(state.get("stage1_run_metadata") or {})
    run_meta["requirement_extractor"] = _build_step_metadata(
        STEP_REQUIREMENT_EXTRACTION, REQUIREMENT_PROMPT_FILE, prompt_template
    )

    return {
        "requirements": req_dicts,
        "excluded_unverified_requirements": excluded_dicts,
        "traceability_warnings": warnings,
        "stage1_run_metadata": run_meta,
    }
