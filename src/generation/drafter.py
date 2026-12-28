"""Source-grounded CV drafting graph node."""

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from generation.claim_validation import (
    canonicalize_role_metadata,
    validate_bullet_factual_entailment,
    validate_cv_bullet_evidence,
    validate_non_role_provenance,
)
from generation.cv_renderer import parse_and_render_structured_cv, render_ats_markdown
from generation.evidence_mapping import build_role_catalog
from generation.formatting import invoke_drafter_llm_with_fallback, invoke_structured_llm, llm_text
from generation.helpers import format_experience_headers, load_prompt
from generation.node_helpers import resolve_max_pages
from generation.state import CVPipelineState
from kb_config import get_model_for_step
from schemas.cv_models import (
    CVRoleEntry,
    DraftNarrativeOutput,
    EducationItem,
    LanguageItem,
    StructuredCVDocument,
)

logger = logging.getLogger(__name__)


def _validate_and_render_draft(
    raw_content: str,
    region: str,
    max_pages: int,
    earlier_career_mode: str,
    cutoff_years: int,
    selected_evidence: list[dict[str, Any]],
    role_catalog: dict[str, dict[str, str]],
    section_order: list[str] | None = None,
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
        section_order=section_order,
    )
    return cv_doc, clean_draft


def _assemble_cv_from_long_draft(
    narrative: DraftNarrativeOutput,
    long_draft: dict[str, Any],
    typed_education: list[dict[str, Any]] | None = None,
    typed_languages: list[dict[str, Any]] | None = None,
) -> StructuredCVDocument:
    """Deterministically assemble locked experience_roles and earlier_career_roles from TailoredLongDraft."""
    phrasing_by_id = {item.evidence_id: item.text.strip() for item in narrative.bullet_phrasings if item.text.strip()}
    experience_roles: list[CVRoleEntry] = []
    earlier_roles: list[CVRoleEntry] = []
    for raw_role in long_draft.get("synthesized_roles", []):
        if not isinstance(raw_role, dict):
            continue
        bullets: list[str] = []
        bullet_ids: list[list[str]] = []
        for raw_bullet in raw_role.get("bullets", []):
            if not isinstance(raw_bullet, dict):
                continue
            ev_ids = [str(eid) for eid in raw_bullet.get("evidence_ids", []) if eid]
            if not ev_ids:
                continue
            text = phrasing_by_id.get(ev_ids[0], str(raw_bullet.get("text") or "")).strip()
            if not text:
                continue
            bullets.append(text)
            bullet_ids.append(ev_ids)
        if not bullets:
            continue
        entry = CVRoleEntry(
            title=str(raw_role.get("title") or ""),
            organization=str(raw_role.get("organization") or ""),
            location=str(raw_role.get("location") or ""),
            dates_display=str(raw_role.get("dates_display") or ""),
            employment_type=str(raw_role.get("employment_type") or "Permanent"),
            scope_summary=str(raw_role.get("scope_summary") or ""),
            bullets=bullets,
            bullet_evidence_ids=bullet_ids,
            technologies=[str(t) for t in raw_role.get("technologies", []) if t],
        )
        if raw_role.get("is_old_role"):
            earlier_roles.append(entry)
        else:
            experience_roles.append(entry)
    education = (
        [EducationItem.model_validate(item) for item in typed_education if isinstance(item, dict)]
        if typed_education
        else narrative.education
    )
    languages = (
        [LanguageItem.model_validate(item) for item in typed_languages if isinstance(item, dict)]
        if typed_languages
        else narrative.languages
    )
    return StructuredCVDocument(
        contact=narrative.contact,
        professional_summary=narrative.professional_summary,
        skill_categories=narrative.skill_categories,
        experience_roles=experience_roles,
        earlier_career_roles=earlier_roles,
        education=education,
        patents_and_publications=narrative.patents_and_publications,
        selected_projects=narrative.selected_projects,
        languages=languages,
    )


def _finalize_assembled_cv(
    assembled_doc: StructuredCVDocument,
    long_draft: dict[str, Any],
    selected_evidence: list[dict[str, Any]],
    role_catalog: dict[str, dict[str, str]],
    region: str,
    max_pages: int,
    earlier_mode: str,
    cutoff_years: int,
    section_order: list[str] | None,
) -> tuple[StructuredCVDocument, str]:
    """Validate provenance and render canonical Markdown for an assembled StructuredCVDocument."""
    structured_dict, _ = parse_and_render_structured_cv(
        assembled_doc.model_dump_json(),
        region=region,
        max_pages=max_pages,
        earlier_career_mode=earlier_mode,
        cutoff_years=cutoff_years,
    )
    cv_doc = StructuredCVDocument.model_validate(structured_dict)
    allowed_ids = {str(item.get("id")) for item in selected_evidence if item.get("id")}
    validate_cv_bullet_evidence(cv_doc, allowed_ids)
    validate_bullet_factual_entailment(cv_doc, selected_evidence)
    validate_non_role_provenance(cv_doc, long_draft)
    cv_doc = canonicalize_role_metadata(cv_doc, selected_evidence, role_catalog)
    clean_draft = render_ats_markdown(
        cv_doc,
        strategy_region=region,
        earlier_career_mode=earlier_mode,
        cutoff_years=cutoff_years,
        section_order=section_order,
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
    role_catalog = build_role_catalog(entries)
    region = str(state.get("target_region") or "emea")
    max_pages = resolve_max_pages(state)
    strategy_meta = state.get("strategy_metadata")
    policy = getattr(strategy_meta, "earlier_career_policy", None)
    earlier_mode = str(getattr(policy, "render_mode", "compact_bullets") or "compact_bullets")
    cutoff_years = int(getattr(policy, "cutoff_years_since_end", 15) or 15)
    section_order = getattr(strategy_meta, "section_order", None)

    long_draft = state.get("long_draft")
    if isinstance(long_draft, dict) and long_draft.get("synthesized_roles"):
        prompt = _build_narrative_prompt(state, selected_evidence, long_draft)
        narrative: DraftNarrativeOutput = invoke_structured_llm(
            llm,
            DraftNarrativeOutput,
            [SystemMessage(content=load_prompt("drafter_system.txt")), HumanMessage(content=prompt)],
        )
        assembled_doc = _assemble_cv_from_long_draft(
            narrative,
            long_draft,
            typed_education=state.get("typed_education"),
            typed_languages=state.get("typed_languages"),
        )
        cv_doc, clean_draft = _finalize_assembled_cv(
            assembled_doc,
            long_draft,
            selected_evidence,
            role_catalog,
            region,
            max_pages,
            earlier_mode,
            cutoff_years,
            section_order,
        )
        return {"structured_cv": cv_doc.model_dump(), "draft_cv": clean_draft}

    prompt = _build_drafter_prompt(state, entries, selected_evidence)
    response = invoke_drafter_llm_with_fallback(llm, load_prompt("drafter_system.txt"), prompt)
    raw_content = llm_text(response.content)
    cv_doc, clean_draft = _validate_and_render_draft(
        raw_content,
        region,
        max_pages,
        earlier_mode,
        cutoff_years,
        selected_evidence,
        role_catalog,
        section_order=section_order,
    )
    return {"structured_cv": cv_doc.model_dump(), "draft_cv": clean_draft}


def node_reviser(state: CVPipelineState) -> dict[str, Any]:
    """Apply bounded 1-pass audit feedback to narrative and bullet phrasings under locked provenance."""
    logger.info("--- NODE G: REVISER ---")
    revision_count = int(state.get("audit_revision_count") or 0) + 1
    long_draft = state.get("long_draft")
    if not isinstance(long_draft, dict) or not long_draft.get("synthesized_roles"):
        return {"audit_revision_count": revision_count, "compression_count": 0}

    llm = get_model_for_step("DRAFTING")
    entries = state.get("selected_entries", [])
    manifest = state.get("selection_manifest") or {}
    selected_evidence = [
        item for item in manifest.get("selected_evidence", []) if isinstance(item, dict)
    ]
    role_catalog = build_role_catalog(entries)
    region = str(state.get("target_region") or "emea")
    max_pages = resolve_max_pages(state)
    strategy_meta = state.get("strategy_metadata")
    policy = getattr(strategy_meta, "earlier_career_policy", None)
    earlier_mode = str(getattr(policy, "render_mode", "compact_bullets") or "compact_bullets")
    cutoff_years = int(getattr(policy, "cutoff_years_since_end", 15) or 15)
    section_order = getattr(strategy_meta, "section_order", None)

    evidence_lines = "\n".join(
        f"- [Evidence ID: {item.get('id', '')}; Source: {item.get('source_ref', '')}; "
        f"Role/project: {item.get('role_or_project', 'Evidence')}] {item.get('text', '')}"
        for item in selected_evidence
    )
    bridge = state.get("skill_bridging_map") or {}
    verified_jd_skills = _extract_verified_jd_skills(state)
    bridge_text = json.dumps(bridge, indent=2) if bridge else "None"
    if verified_jd_skills:
        bridge_text += "\n\nVERIFIED JD-MATCHED SKILLS (MUST INCLUDE IN Key Skills): " + ", ".join(verified_jd_skills)
    reviser_prompt = (
        load_prompt("reviser.txt")
        .replace("{job_description}", str(state.get("job_description") or ""))
        .replace("{draft_cv}", str(state.get("draft_cv") or ""))
        .replace("{audit_feedback}", str(state.get("audit_feedback") or ""))
        .replace("{strategy_info}", str(state.get("strategy_info") or ""))
        .replace("{skill_bridging_map}", bridge_text)
        .replace("{evidence_manifest}", evidence_lines or "None")
    )
    narrative: DraftNarrativeOutput = invoke_structured_llm(
        llm,
        DraftNarrativeOutput,
        [SystemMessage(content=load_prompt("drafter_system.txt")), HumanMessage(content=reviser_prompt)],
    )
    assembled_doc = _assemble_cv_from_long_draft(
        narrative,
        long_draft,
        typed_education=state.get("typed_education"),
        typed_languages=state.get("typed_languages"),
    )
    cv_doc, clean_draft = _finalize_assembled_cv(
        assembled_doc,
        long_draft,
        selected_evidence,
        role_catalog,
        region,
        max_pages,
        earlier_mode,
        cutoff_years,
        section_order,
    )
    return {
        "structured_cv": cv_doc.model_dump(),
        "draft_cv": clean_draft,
        "audit_revision_count": revision_count,
        "compression_count": 0,
    }


def _format_non_role_entities(entities: list[dict[str, Any]], source_type: str | tuple[str, ...]) -> str:
    """Format selected typed non-role entities for one section."""
    allowed = {source_type} if isinstance(source_type, str) else set(source_type)
    lines = [
        f"- [Evidence ID: {item.get('id', '')}; Source: {item.get('source_ref', '')}; "
        f"Title: {item.get('role_or_project', '')}] {item.get('text', '')}"
        for item in entities
        if item.get("source_type") in allowed
    ]
    return "\n".join(lines) if lines else "None"


def _format_long_draft_roles(long_draft: dict[str, Any], entries: list[str]) -> str:
    """Format canonical role headers from typed TailoredLongDraft when available."""
    roles = long_draft.get("synthesized_roles")
    if not isinstance(roles, list) or not roles:
        return format_experience_headers(entries)
    lines: list[str] = []
    for role in roles:
        if not isinstance(role, dict):
            continue
        lines.append(
            f"- Role: {role.get('title', '')} | Organization: {role.get('organization', '')} | "
            f"Location: {role.get('location', '')} | Dates: {role.get('dates_display', '')}"
        )
    return "\n".join(lines) if lines else format_experience_headers(entries)


def _build_narrative_prompt(
    state: CVPipelineState,
    selected_evidence: list[dict[str, Any]],
    long_draft: dict[str, Any],
) -> str:
    """Render prompt inputs for locked-role DraftNarrativeOutput generation."""
    lines = [
        f"- [Evidence ID: {item.get('id', '')}; Source: {item.get('source_ref', '')}; "
        f"Source files: {', '.join(item.get('source_files', []))}; "
        f"Role/project: {item.get('role_or_project', 'Evidence')}"
        f"{'; PROTECTED_SOLE_JD_EVIDENCE' if item.get('is_sole_requirement_support') else ''}] "
        f"{item.get('text', '')}"
        for item in selected_evidence
    ]
    non_role_raw = long_draft.get("selected_non_role_entities", [])
    non_role = [item for item in non_role_raw if isinstance(item, dict)]
    typed_edu = state.get("typed_education")
    if isinstance(typed_edu, list) and typed_edu:
        education_text = "\n".join(
            f"- {item.get('degree', '')} | {item.get('institution', '')} | "
            f"{item.get('location', '')} | {item.get('year', '')}"
            for item in typed_edu
            if isinstance(item, dict)
        )
    else:
        education_text = "\n\n".join(state.get("education_entries", []))
    return load_prompt("drafter_narrative_user.txt").format(
        job_description=state.get("job_description", ""),
        feedback_instruction=_format_drafter_feedback(state),
        strategy_info=state.get("strategy_info", ""),
        selection_manifest_text="\n".join(lines) if lines else "None",
        skill_bridge_text=json.dumps(state.get("skill_bridging_map", {}), indent=2)
        if state.get("skill_bridging_map")
        else "None",
        projects_text=_format_non_role_entities(non_role, "project"),
        patents_text=_format_non_role_entities(non_role, "patent"),
        education_text=education_text,
        skills_text=_format_skills(state),
    )


def _build_drafter_prompt(
    state: CVPipelineState,
    entries: list[str],
    selected_evidence: list[dict[str, Any]],
) -> str:
    """Render prompt inputs from pipeline state, typed TailoredLongDraft, and selected evidence."""
    lines = [
        f"- [Evidence ID: {item.get('id', '')}; Source: {item.get('source_ref', '')}; "
        f"Source files: {', '.join(item.get('source_files', []))}; "
        f"Role/project: {item.get('role_or_project', 'Evidence')}"
        f"{'; PROTECTED_SOLE_JD_EVIDENCE' if item.get('is_sole_requirement_support') else ''}] "
        f"{item.get('text', '')}"
        for item in selected_evidence
    ]
    long_draft = state.get("long_draft")
    if isinstance(long_draft, dict):
        non_role_raw = long_draft.get("selected_non_role_entities", [])
        non_role = [item for item in non_role_raw if isinstance(item, dict)]
        chronological_text = _format_long_draft_roles(long_draft, entries)
        projects_text = _format_non_role_entities(non_role, "project")
        patents_text = _format_non_role_entities(non_role, ("patent", "publication"))
        notes_text = _format_non_role_entities(non_role, "note")
        case_studies_text = _format_non_role_entities(non_role, "case_study")
    else:
        chronological_text = format_experience_headers(entries)
        projects_text = "\n\n".join(state.get("projects_entries", []))
        patents_text = "\n\n".join(state.get("published_works_entries", []))
        notes_text = "\n\n".join(state.get("notes_entries", []))
        case_studies_text = "\n\n".join(state.get("case_studies_entries", []))

    return load_prompt("drafter_user.txt").format(
        job_description=state.get("job_description", ""),
        feedback_instruction=_format_drafter_feedback(state),
        strategy_info=state.get("strategy_info", ""),
        selection_manifest_text="\n".join(lines) if lines else "None",
        skill_bridge_text=json.dumps(state.get("skill_bridging_map", {}), indent=2)
        if state.get("skill_bridging_map")
        else "None",
        few_shots_text="\n\n".join(state.get("few_shot_examples", [])),
        chronological_entries_text=chronological_text,
        projects_text=projects_text,
        patents_text=patents_text,
        notes_text=notes_text,
        case_studies_text=case_studies_text,
        education_text="\n\n".join(state.get("education_entries", [])),
        skills_text=_format_skills(state),
    )


def _format_drafter_feedback(state: CVPipelineState) -> str:
    """Include explicit refiner density/length feedback instructions."""
    if state.get("refiner_feedback"):
        return f"\nCRITICAL DENSITY/LENGTH FEEDBACK: {state['refiner_feedback']}"
    return ""


def _extract_verified_jd_skills(state: CVPipelineState) -> list[str]:
    """Return verified candidate skills that match JD primary keywords or requirement keywords."""
    candidate_skills = [str(s).strip() for s in (state.get("all_candidate_skills") or []) if str(s).strip()]
    if not candidate_skills:
        return []
    jd_terms = {str(k).strip().lower() for k in (state.get("primary_keywords") or []) if str(k).strip()}
    manifest = state.get("selection_manifest") or {}
    for req in manifest.get("requirements", []):
        if isinstance(req, dict):
            for kw in req.get("keywords", []):
                if str(kw).strip():
                    jd_terms.add(str(kw).strip().lower())
    return [skill for skill in candidate_skills if skill.lower() in jd_terms]


def _format_skills(state: CVPipelineState) -> str:
    """Format verified skills, JD-matched verified skills, and spoken languages for the drafter prompt."""
    skills_text = "\n".join(state.get("skills_entries", []))
    verified_jd_skills = _extract_verified_jd_skills(state)
    if verified_jd_skills:
        skills_text += "\n\nVERIFIED JD-MATCHED SKILLS (MUST INCLUDE IN Key Skills): " + ", ".join(verified_jd_skills)
    languages = state.get("languages_entries", [])
    if languages:
        skills_text += "\n\nSPOKEN LANGUAGES:\n" + "\n".join(languages)
    return skills_text
