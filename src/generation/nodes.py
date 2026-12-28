"""Nodes for the CV generation pipeline graph."""

import json
import logging
from typing import Any, Literal

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from generation.asset_retrieval import retrieve_typed_assets, retrieve_typed_case_studies
from generation.audit_checks import evaluate_audit_result
from generation.claim_validation import (
    validate_compression_manifest,
    validate_cv_bullet_evidence,
)
from generation.cv_renderer import (
    render_ats_markdown,
)
from generation.formatting import (
    check_typesetting_budget as check_typesetting_budget,
)
from generation.node_helpers import (
    resolve_max_pages as _resolve_max_pages,
    retrieve_typed_education,
    retrieve_typed_experiences,
    retrieve_typed_languages,
)
from generation.evidence_mapping import extract_requirements_from_jd, parse_experience_entry_to_dict
from generation.helpers import (
    _resolve_compressed_cv_doc,
    _resolve_compressor_input,
    _resolve_target_employer_slug,
    assemble_role_evidence_bundles,
    discover_available_strategies,
    extract_linked_asset_slugs,
    generate_skill_bridging_map,
    get_subject_info,
    llm_text,
    load_prompt,
    resolve_regional_strategy,
    resolve_track_strategy,
    retrieve_and_deduplicate_education,
    retrieve_and_score_case_studies,
    retrieve_and_score_notes,
    retrieve_and_score_projects,
    retrieve_and_score_published_works,
    retrieve_few_shots,
    retrieve_languages,
    retrieve_raw_experiences,
    retrieve_voice_guide,
    robust_json_loads,
)
from generation.drafter import node_drafter, node_reviser
from generation.strategy import build_role_context_info, reconcile_location_strategy, reconcile_track_strategy
from schemas.cv_models import StructuredCVDocument
import generation.skills_helper as skills_helper
from generation.state import AnalyzerOutput, CVPipelineState, RegionalStrategy, TrackStrategy
from kb_config import get_model_for_step, get_strategy_default, get_wiki_dir

logger = logging.getLogger(__name__)

__all__ = [
    "node_analyzer",
    "node_retriever",
    "node_drafter",
    "node_reviser",
    "node_refiner",
    "node_compressor",
    "node_auditor",
]


def node_analyzer(state: CVPipelineState) -> dict[str, Any]:
    """Analyze the job description, extract keywords, expected format, location, employer vs. agency, and strategy."""
    logger.info("--- NODE A: ANALYZER ---")
    llm = get_model_for_step("ANALYSIS", format="json")
    jd = str(state.get("job_description") or state.get("job_description_raw") or "")

    wiki_dir = get_wiki_dir()
    available_locations, available_tracks = discover_available_strategies(wiki_dir)
    default_strategy = get_strategy_default()
    if not available_tracks:
        available_tracks = [
            "engineering-management",
            "staff-principal",
            "executive",
            "startup-founding-engineer",
            "general-engineering",
        ]

    analyzer_template = load_prompt("analyzer.txt")
    prompt = (
        analyzer_template.replace("{AVAILABLE_STRATEGIES}", ", ".join(available_locations))
        .replace("{AVAILABLE_TRACKS}", ", ".join(available_tracks))
        .replace("{DEFAULT_STRATEGY}", default_strategy)
        .replace("{JOB_DESCRIPTION}", jd)
    )

    response = llm.invoke([HumanMessage(content=prompt)])
    content = llm_text(response.content)

    try:
        raw_data = robust_json_loads(content)
        parsed = AnalyzerOutput.model_validate(raw_data)
        persona = raw_data.get("persona", content)
        keywords = parsed.keywords
        locations = parsed.locations
        expectations = parsed.expectations
        career_stream = str(raw_data.get("career_stream", ""))
        career_level = str(raw_data.get("career_level", ""))
        work_mode = parsed.work_mode
        employment_contract = parsed.employment_contract
        host_country = parsed.host_country
        job_family = parsed.job_family
        industry_domain = parsed.industry_domain
        employer_archetype = parsed.employer_archetype
        parallel_venture_policy = parsed.parallel_venture_policy
        region = reconcile_location_strategy(
            str(raw_data.get("suggested_region", default_strategy)).lower(),
            locations,
            jd,
            available_locations,
            default_strategy=default_strategy,
            host_country=host_country,
            work_mode=work_mode,
            wiki_dir=wiki_dir,
        )
        org_type, agency_name, employer_name, target_org = _resolve_target_employer_slug(raw_data)
        target_role = parsed.target_role
        raw_track = str(raw_data.get("suggested_track", "")).lower()
        track = reconcile_track_strategy(
            raw_track,
            target_role,
            available_tracks,
            career_stream=career_stream,
            career_level=career_level,
            employer_archetype=employer_archetype,
            wiki_dir=wiki_dir,
        )
        if track == "startup-founding-engineer" or employer_archetype == "early_stage_startup":
            parallel_venture_policy = "highlight_entrepreneurial"
    except Exception as e:
        raise ValueError("Analyzer output or strategy reconciliation failed") from e

    strategy_override = state.get("strategy_override", "")
    if strategy_override:
        logger.info("Bypassing analyzer strategy inference. Using override: %s", strategy_override)
        region = strategy_override.lower()

    track_override = state.get("track_override", "")
    if track_override:
        logger.info("Bypassing analyzer track inference. Using override: %s", track_override)
        track = track_override.lower()

    req_models = extract_requirements_from_jd(jd, persona) if jd.strip() else []
    req_dicts = [req.model_dump() for req in req_models]

    return {
        "job_description": jd,
        "target_persona": persona,
        "primary_keywords": keywords,
        "requirements": req_dicts,
        "target_region": region,
        "target_track": track,
        "target_locations": locations,
        "cv_expectations": expectations,
        "posting_organization_type": org_type,
        "recruitment_agency_name": agency_name,
        "target_employer_name": employer_name,
        "target_organization_slug": target_org,
        "target_role": target_role,
        "career_stream": career_stream or "professional_ic",
        "career_level": career_level or "senior",
        "work_mode": work_mode,
        "employment_contract": employment_contract,
        "host_country": host_country,
        "job_family": job_family,
        "industry_domain": industry_domain,
        "employer_archetype": employer_archetype,
        "parallel_venture_policy": parallel_venture_policy,
    }


def node_retriever(state: CVPipelineState) -> dict[str, Any]:
    """Retrieve education, skills, projects, patents, notes, voice guide, role bundles, and match experiences."""
    logger.info("--- NODE B: RETRIEVER ---")
    llm = get_model_for_step("RETRIEVAL", format="json")

    keywords = state.get("primary_keywords", [])
    region = state.get("target_region", get_strategy_default())
    track = state.get("target_track", "engineering-management")
    locations = state.get("target_locations", [])
    expectations = state.get("cv_expectations", "")

    wiki_dir = get_wiki_dir()

    strategy_text, pdf_template = resolve_regional_strategy(wiki_dir, region)
    track_strategy_text = resolve_track_strategy(wiki_dir, track)
    strategy_obj = RegionalStrategy.from_markdown(strategy_text)
    track_obj = TrackStrategy.from_markdown(track_strategy_text)

    selected_content, retrieved_exp_slugs = retrieve_raw_experiences(
        wiki_dir=wiki_dir,
        org_culture=track_obj.org_culture,
        parallel_venture_policy=str(state.get("parallel_venture_policy") or "strict_single_timeline"),
    )
    typed_exp_records, _ = retrieve_typed_experiences(
        wiki_dir=wiki_dir,
        org_culture=track_obj.org_culture,
        parallel_venture_policy=str(state.get("parallel_venture_policy") or "strict_single_timeline"),
    )
    education_content = retrieve_and_deduplicate_education(wiki_dir)
    typed_education = [item.model_dump() for item in retrieve_typed_education(wiki_dir)]

    skills_dir = wiki_dir / "wiki" / "skills"
    skills_content = skills_helper.get_compact_skills_list(skills_dir, retrieved_exp_slugs)
    all_candidate_skills = skills_helper.get_all_candidate_skills(wiki_dir)

    linked_project_slugs = (
        {s.lower() for r in typed_exp_records for s in r.linked_projects}
        or extract_linked_asset_slugs(selected_content, "projects")
    )
    linked_work_slugs = (
        {s.lower() for r in typed_exp_records for s in r.linked_published_works}
        or (
            extract_linked_asset_slugs(selected_content, "publications")
            | extract_linked_asset_slugs(selected_content, "patents")
        )
    )
    linked_cs_slugs = (
        {s.lower() for r in typed_exp_records for s in r.linked_case_studies}
        or extract_linked_asset_slugs(selected_content, "case_studies")
    )

    projects_entries = retrieve_and_score_projects(wiki_dir, keywords, retrieved_exp_slugs, linked_project_slugs)
    published_works_entries = retrieve_and_score_published_works(
        wiki_dir, keywords, retrieved_exp_slugs, linked_work_slugs
    )
    notes_entries = retrieve_and_score_notes(wiki_dir, keywords, retrieved_exp_slugs)
    case_studies_entries = retrieve_and_score_case_studies(
        wiki_dir, keywords, retrieved_exp_slugs, linked_cs_slugs
    )
    typed_experiences = [
        {**r.model_dump(), "source_files": r.sources}
        for r in typed_exp_records
    ] or [parse_experience_entry_to_dict(e) for e in selected_content]
    typed_case_studies = [
        cs.model_dump()
        for cs in retrieve_typed_case_studies(wiki_dir, keywords, retrieved_exp_slugs, linked_cs_slugs)
    ]
    typed_projects = [
        a.model_dump()
        for a in retrieve_typed_assets(wiki_dir, "projects", "project", keywords, retrieved_exp_slugs, linked_project_slugs, limit=3)
    ]
    typed_published_works = [
        a.model_dump()
        for a in (
            retrieve_typed_assets(wiki_dir, "patents", "patent", keywords, retrieved_exp_slugs, linked_work_slugs, limit=6)
            + retrieve_typed_assets(
                wiki_dir, "publications", "publication", keywords, retrieved_exp_slugs, linked_work_slugs, limit=6
            )
        )
    ]
    typed_notes = [
        a.model_dump()
        for a in retrieve_typed_assets(wiki_dir, "notes", "note", keywords, retrieved_exp_slugs, limit=5)
    ]
    few_shot_examples = retrieve_few_shots(wiki_dir, keywords)
    languages_content = retrieve_languages(wiki_dir)
    typed_languages = [item.model_dump() for item in retrieve_typed_languages(wiki_dir)]
    voice_guide = retrieve_voice_guide(wiki_dir)
    role_bundles = assemble_role_evidence_bundles(wiki_dir, selected_content)

    skill_bridging_map = generate_skill_bridging_map(llm, skills_content, keywords)
    subject_info = get_subject_info(wiki_dir)

    context_info = build_role_context_info(
        dict(state),
        subject_info,
        voice_guide,
        locations,
        expectations,
        strategy_obj.max_pages,
        region,
        strategy_text,
        track,
        track_strategy_text,
    )

    return {
        "selected_entries": selected_content,
        "role_bundles": role_bundles,
        "education_entries": education_content,
        "typed_education": typed_education,
        "skills_entries": skills_content,
        "all_candidate_skills": all_candidate_skills,
        "languages_entries": languages_content,
        "typed_languages": typed_languages,
        "projects_entries": projects_entries,
        "published_works_entries": published_works_entries,
        "notes_entries": notes_entries,
        "case_studies_entries": case_studies_entries,
        "typed_experiences": typed_experiences,
        "typed_case_studies": typed_case_studies,
        "typed_projects": typed_projects,
        "typed_published_works": typed_published_works,
        "typed_notes": typed_notes,
        "few_shot_examples": few_shot_examples,
        "skill_bridging_map": skill_bridging_map,
        "voice_guide": voice_guide,
        "strategy_info": context_info,
        "strategy_metadata": strategy_obj,
        "track_strategy_info": track_strategy_text,
        "track_strategy_metadata": track_obj,
        "target_track": track,
        "pdf_template": pdf_template,
    }


def node_refiner(state: CVPipelineState) -> Command[Literal["compressor", "evidence_validator"]]:
    """Verify that the drafted CV does not violate calibrated typesetting limits."""
    logger.info("--- NODE D: REFINER GUARD ---")
    draft = state.get("draft_cv", "")
    max_pages = _resolve_max_pages(state)
    is_over, feedback, words, bullets = check_typesetting_budget(draft, max_pages)

    compression_count = state.get("compression_count", 0)

    if is_over:
        goto_node: Literal["compressor", "evidence_validator"] = (
            "compressor" if compression_count < 2 else "evidence_validator"
        )
        overflow_warning = (
            f"Page budget ({max_pages}p) still exceeded after 2 compression passes ({words} words, {bullets} bullets)."
            if goto_node == "evidence_validator"
            else ""
        )
        if goto_node == "compressor":
            logger.warning(
                "Refiner guard triggered fast compressor (pass %d/2) due to page budget overflow.",
                compression_count + 1,
            )
        logger.warning("Refiner guard: over budget (%d words, %d bullets, max %d pages).", words, bullets, max_pages)
        return Command(
            update={
                "refiner_feedback": feedback,
                "total_words": words,
                "total_bullet_lines": bullets,
                "budget_overflow_warning": overflow_warning,
            },
            goto=goto_node,
        )

    logger.info("Refiner guard: within budget (%d words, %d bullets, max %d pages).", words, bullets, max_pages)
    return Command(
        update={
            "refiner_feedback": "",
            "total_words": words,
            "total_bullet_lines": bullets,
            "budget_overflow_warning": "",
        },
        goto="evidence_validator",
    )


def _format_compression_priority_guidance(manifest: dict[str, Any]) -> str:
    """Format protected sole-support evidence IDs and bullet utility priorities for compressor."""
    sole_ids = [str(eid) for eid in manifest.get("sole_support_evidence_ids", []) if eid]
    selected = [item for item in manifest.get("selected_evidence", []) if isinstance(item, dict)]
    lines: list[str] = []
    if sole_ids:
        lines.append("PROTECTED sole essential-requirement evidence IDs (do not omit): " + ", ".join(sole_ids))
    if selected:
        scored = sorted(
            selected,
            key=lambda item: float(item.get("priority_score") or item.get("existing_role_score") or 0.0),
        )
        lowest = [f"{item.get('id', '')} ({item.get('role_or_project', '')})" for item in scored[:5]]
        lines.append("Lowest-priority evidence candidates for trimming/condensing first: " + ", ".join(lowest))
    return "\n".join(lines) if lines else "None"


def node_compressor(state: CVPipelineState) -> dict[str, Any]:
    """Compress the drafted CV to strictly fit the typesetting page budget returning typed data."""
    logger.info("--- NODE E: FAST COMPRESSOR ---")
    llm = get_model_for_step("COMPRESSION")

    draft = state.get("draft_cv", "")
    jd = state.get("job_description", "")
    max_pages = _resolve_max_pages(state)
    word_limit = 500 if max_pages == 1 else (1550 if max_pages == 3 else (max_pages * 500 if max_pages >= 4 else 1050))
    bullet_limit = 20 if max_pages == 1 else (62 if max_pages == 3 else (max_pages * 20 if max_pages >= 4 else 42))

    current_words = state.get("total_words", len(draft.split()))
    current_bullets = state.get("total_bullet_lines", 0)
    current_metrics = f"{current_words} words, {current_bullets} bullet lines"
    refiner_feedback = state.get("refiner_feedback", "")
    cv_input = _resolve_compressor_input(state, draft)

    manifest = state.get("selection_manifest") or {}
    priority_guidance = _format_compression_priority_guidance(manifest)

    compressor_template = load_prompt("compressor.txt")
    prompt = (
        compressor_template.replace("{max_pages}", str(max_pages))
        .replace("{target_words}", str(word_limit))
        .replace("{target_bullet_lines}", str(bullet_limit))
        .replace("{current_metrics}", current_metrics)
        .replace("{refiner_feedback}", refiner_feedback)
        .replace("{priority_guidance}", priority_guidance)
        .replace("{structured_cv_json}", cv_input)
        .replace("{job_description}", jd)
    )

    region = str(state.get("target_region") or "emea")
    compression_count = state.get("compression_count", 0) + 1
    before_doc = StructuredCVDocument.model_validate(state.get("structured_cv") or {})
    cv_doc = _resolve_compressed_cv_doc(llm, prompt, state, max_pages)
    validate_compression_manifest(before_doc, cv_doc)
    selected_ids = {
        str(item.get("id"))
        for item in manifest.get("selected_evidence", [])
        if isinstance(item, dict) and item.get("id")
    }
    validate_cv_bullet_evidence(cv_doc, selected_ids)

    ec_policy = getattr(state.get("strategy_metadata"), "earlier_career_policy", None)
    ec_mode = str(getattr(ec_policy, "render_mode", "compact_bullets") or "compact_bullets")
    ec_cutoff = int(getattr(ec_policy, "cutoff_years_since_end", 15) or 15)
    section_order = getattr(state.get("strategy_metadata"), "section_order", None)
    rendered_md = render_ats_markdown(
        cv_doc,
        strategy_region=region,
        earlier_career_mode=ec_mode,
        cutoff_years=ec_cutoff,
        section_order=section_order,
    )
    return {
        "structured_cv": cv_doc.model_dump(),
        "draft_cv": rendered_md,
        "compression_count": compression_count,
    }


def node_auditor(state: CVPipelineState) -> Command[Literal["reviser", "__end__"]]:
    """Run the HR/ATS review and route to 1 bounded revision pass when needed."""
    logger.info("--- NODE D: AUDITOR ---")
    llm = get_model_for_step("AUDIT")

    jd = state.get("job_description", "")
    draft = state.get("draft_cv", "")
    strategy = state.get("strategy_info", "")

    auditor_template = load_prompt("auditor.txt")
    skills = list(state.get("skills_entries", []))
    all_skills = state.get("all_candidate_skills", [])
    if all_skills:
        skills.append("All Verified Wiki Skills: " + ", ".join(all_skills))
    languages_entries = [str(lang).strip() for lang in (state.get("languages_entries") or []) if str(lang).strip()]
    if languages_entries:
        skills.append("\nVerified Candidate Languages (from wiki):\n" + "\n".join(languages_entries))
    manifest = state.get("selection_manifest") or {}
    selected_evidence = [
        item for item in manifest.get("selected_evidence", []) if isinstance(item, dict)
    ]
    if selected_evidence:
        evidence_lines = [
            f"- [{item.get('id', '')}] ({item.get('role_or_project', '')}) {item.get('text', '')}"
            for item in selected_evidence
        ]
        skills.append("\nVerified Selected Career Evidence (source-backed claims):\n" + "\n".join(evidence_lines))
    skills_text = "\n".join(skills)
    skill_bridge = state.get("skill_bridging_map", {})
    skill_bridge_str = json.dumps(skill_bridge, indent=2) if skill_bridge else "None"

    prompt = (
        auditor_template.replace("{job_description}", jd)
        .replace("{draft_cv}", draft)
        .replace("{candidate_skills}", skills_text)
        .replace("{skill_bridging_map}", skill_bridge_str)
        .replace("{strategy_info}", strategy)
    )

    response = llm.invoke([HumanMessage(content=prompt)])
    feedback = llm_text(response.content).strip()
    max_pages = _resolve_max_pages(state)
    audit_passed, ats_score, checklist, stored_feedback = evaluate_audit_result(feedback, draft, max_pages=max_pages)
    revision_count = int(state.get("audit_revision_count") or 0)
    needs_revision = revision_count < 1 and (not audit_passed or bool(checklist))
    goto_node: Literal["reviser", "__end__"] = "reviser" if needs_revision else "__end__"
    return Command(
        update={
            "hr_review_critique": feedback,
            "hr_review_status": "pass" if audit_passed else "review_required",
            "ats_scorecard": ats_score,
            "audit_feedback": stored_feedback,
            "iteration_count": state.get("iteration_count", 0) + 1,
        },
        goto=goto_node,
    )
