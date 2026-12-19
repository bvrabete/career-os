"""Source-grounded CV drafting graph node."""

import json
import logging
from typing import Any

from generation.claim_validation import canonicalize_role_metadata, validate_cv_bullet_evidence
from generation.cv_renderer import parse_and_render_structured_cv, render_ats_markdown
from generation.evidence_mapping import parse_experience_entry_to_dict
from generation.formatting import invoke_drafter_llm_with_fallback, llm_text, strip_wikilinks
from generation.helpers import format_experience_headers, load_prompt
from generation.node_helpers import resolve_max_pages
from generation.state import CVPipelineState
from kb_config import get_model_for_step
from schemas.cv_models import StructuredCVDocument

logger = logging.getLogger(__name__)


def _validate_and_render_draft(
    raw_content: str,
    region: str,
    max_pages: int,
    earlier_career_mode: str,
    cutoff_years: int,
    selected_evidence: list[dict[str, Any]],
    role_catalog: dict[str, dict[str, str]],
) -> tuple[StructuredCVDocument, str]:
    """Validate draft provenance, restore source role metadata, and render the canonical CV."""
    structured_dict, _ = parse_and_render_structured_cv(
        raw_content,
        region=region,
        max_pages=max_pages,
        earlier_career_mode=earlier_career_mode,
        cutoff_years=cutoff_years,
    )
    cv_doc = StructuredCVDocument.model_validate(structured_dict)
    allowed_ids = {str(item.get("id")) for item in selected_evidence if item.get("id")}
    validate_cv_bullet_evidence(cv_doc, allowed_ids)
    cv_doc = canonicalize_role_metadata(cv_doc, selected_evidence, role_catalog)
    clean_draft = render_ats_markdown(
        cv_doc,
        strategy_region=region,
        earlier_career_mode=earlier_career_mode,
        cutoff_years=cutoff_years,
    )
    return cv_doc, clean_draft


def node_drafter(state: CVPipelineState) -> dict[str, Any]:
    """Draft, provenance-check, canonicalize, and render the tailored CV."""
    logger.info("--- NODE C: DRAFTER ---")
    llm = get_model_for_step("DRAFTING")
    entries = state.get("selected_entries", [])
    manifest = state.get("selection_manifest") or {}
    selected_evidence = [
        item for item in manifest.get("selected_evidence", []) if isinstance(item, dict)
    ]
    role_catalog = {
        str(parsed["source_ref"]): {
            key: str(parsed.get(key) or "")
            for key in ("title", "organization", "location", "dates_display", "employment_type")
        }
        for entry in entries
        if (parsed := parse_experience_entry_to_dict(entry)).get("source_ref")
    }
    prompt = _build_drafter_prompt(state, entries, selected_evidence)
    response = invoke_drafter_llm_with_fallback(llm, load_prompt("drafter_system.txt"), prompt)
    raw_content = strip_wikilinks(llm_text(response.content))
    region = str(state.get("target_region") or "emea")
    max_pages = resolve_max_pages(state)
    strategy_meta = state.get("strategy_metadata")
    policy = getattr(strategy_meta, "earlier_career_policy", None)
    earlier_mode = str(getattr(policy, "render_mode", "compact_bullets") or "compact_bullets")
    cutoff_years = int(getattr(policy, "cutoff_years_since_end", 15) or 15)
    try:
        cv_doc, clean_draft = _validate_and_render_draft(
            raw_content, region, max_pages, earlier_mode, cutoff_years, selected_evidence, role_catalog
        )
    except ValueError as validation_error:
        logger.warning("Drafter output failed provenance validation; requesting one correction: %s", validation_error)
        correction_prompt = _build_correction_prompt(prompt, raw_content, validation_error)
        response = invoke_drafter_llm_with_fallback(llm, load_prompt("drafter_system.txt"), correction_prompt)
        raw_content = strip_wikilinks(llm_text(response.content))
        cv_doc, clean_draft = _validate_and_render_draft(
            raw_content, region, max_pages, earlier_mode, cutoff_years, selected_evidence, role_catalog
        )
    return {"structured_cv": cv_doc.model_dump(), "draft_cv": clean_draft}


def _build_drafter_prompt(
    state: CVPipelineState,
    entries: list[str],
    selected_evidence: list[dict[str, Any]],
) -> str:
    """Render prompt inputs from pipeline state and the selected evidence manifest."""
    lines = [
        f"- [Evidence ID: {item.get('id', '')}; Source: {item.get('source_ref', '')}; "
        f"Source files: {', '.join(item.get('source_files', []))}; "
        f"Role/project: {item.get('role_or_project', 'Evidence')}] {item.get('text', '')}"
        for item in selected_evidence
    ]
    return load_prompt("drafter_user.txt").format(
        job_description=state.get("job_description", ""),
        feedback_instruction=_format_drafter_feedback(state),
        strategy_info=state.get("strategy_info", ""),
        selection_manifest_text="\n".join(lines) if lines else "None",
        skill_bridge_text=json.dumps(state.get("skill_bridging_map", {}), indent=2)
        if state.get("skill_bridging_map")
        else "None",
        few_shots_text="\n\n".join(state.get("few_shot_examples", [])),
        chronological_entries_text=format_experience_headers(entries),
        projects_text="\n\n".join(state.get("projects_entries", [])),
        patents_text="\n\n".join(state.get("patents_entries", [])),
        notes_text="\n\n".join(state.get("notes_entries", [])),
        case_studies_text="\n\n".join(state.get("case_studies_entries", [])),
        education_text="\n\n".join(state.get("education_entries", [])),
        skills_text=_format_skills(state),
    )


def _format_drafter_feedback(state: CVPipelineState) -> str:
    """Combine explicit audit and length feedback instructions."""
    feedback = ""
    if state.get("audit_feedback"):
        feedback += f"\nCRITICAL AUDIT FEEDBACK TO INCORPORATE: {state['audit_feedback']}"
    if state.get("refiner_feedback"):
        feedback += f"\nCRITICAL DENSITY/LENGTH FEEDBACK: {state['refiner_feedback']}"
    return feedback


def _format_skills(state: CVPipelineState) -> str:
    """Format verified skills and spoken languages for the drafter prompt."""
    skills_text = "\n".join(state.get("skills_entries", []))
    languages = state.get("languages_entries", [])
    if languages:
        skills_text += "\n\nSPOKEN LANGUAGES:\n" + "\n".join(languages)
    return skills_text


def _build_correction_prompt(prompt: str, raw_content: str, error: ValueError) -> str:
    """Ask for one complete correction without relaxing source and evidence requirements."""
    return (
        f"{prompt}\n\n"
        "CORRECTION REQUIRED: Your previous JSON failed deterministic role and evidence validation. "
        f"Failure: {error}\n"
        "Return the complete corrected JSON. Copy each role title, employer, location, dates, and employment "
        "type from CAREER ENTRIES exactly. Every role bullet must have a non-empty matching evidence ID group. "
        "Do not include a role or bullet that cannot be linked to the provided source evidence.\n"
        f"Previous JSON response:\n{raw_content}"
    )
