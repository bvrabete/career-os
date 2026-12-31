"""LangGraph pipeline nodes for Coverage-Aware Evidence Selection."""

import datetime
import logging
from typing import Any

from generation.cv_renderer import _extract_role_year_bounds
from generation.evidence_mapping import (
    assign_redundancy_groups,
    build_role_catalog,
    compute_requirement_supports,
    extract_candidate_evidence_items,
    map_roles_to_requirements,
    parse_asset_entry_to_dict,
    parse_experience_entry_to_dict,
)
from generation.evidence_selection import optimize_evidence_selection
from generation.state import (
    CVPipelineState,
    EvidenceItem,
    JobRequirement,
    SelectionConfig,
    SynthesizedBullet,
    SynthesizedRole,
    TailoredLongDraft,
)
from kb_config import get_coverage_selection_config, get_model_for_step


def _coerce_asset_record(asset: Any, asset_type: str) -> dict[str, Any]:
    """Normalize a typed AssetRecord dict or legacy string entry without losing metadata."""
    if isinstance(asset, dict):
        if "body" in asset and "description" not in asset:
            return {
                **asset,
                "description": asset["body"],
                "summary": asset["body"],
                "abstract": asset["body"],
                "text": asset["body"],
            }
        return asset
    return parse_asset_entry_to_dict(str(asset), asset_type)


def _filter_eligible_requirements(raw_reqs: Any) -> tuple[list[JobRequirement], list[dict[str, Any]]]:
    """Return (eligible JobRequirement models, excluded raw requirement dicts); strictly reject unverified items."""
    if not isinstance(raw_reqs, list):
        raise ValueError("Requirement mapper requires upstream requirements list from requirement_extractor.")
    eligible: list[JobRequirement] = []
    excluded: list[dict[str, Any]] = []
    for item in raw_reqs:
        if isinstance(item, dict) and item.get("eligible_for_selection") is False:
            excluded.append(item)
            continue
        eligible.append(JobRequirement.model_validate(item) if isinstance(item, dict) else item)
    return eligible, excluded


def node_requirement_mapper(state: CVPipelineState) -> dict[str, Any]:
    """Node: Normalize typed wiki records into EvidenceItem records and map against verified JD requirements."""
    logging.info("--- NODE S1: REQUIREMENT MAPPER ---")
    if "requirements" not in state or state.get("requirements") is None:
        raise ValueError(
            "Requirement mapper requires upstream requirements from requirement_extractor "
            "(silent upstream re-execution is prohibited)."
        )

    req_models, excluded_inline = _filter_eligible_requirements(state.get("requirements"))
    prior_excluded = [
        item for item in (state.get("excluded_unverified_requirements") or []) if isinstance(item, dict)
    ]
    if not req_models:
        excluded_count = max(len(excluded_inline), len(prior_excluded))
        raise ValueError(
            f"Stage 1 traceability handoff gate blocked evidence mapping: 0 quote-verified requirements remain "
            f"(excluded unverified requirements: {excluded_count}). Inspect the saved Stage 1 snapshot."
        )
    req_dicts = [req.model_dump() for req in req_models]

    experiences_raw = state.get("typed_experiences") or state.get("selected_entries") or []
    exp_dicts: list[dict[str, Any]] = []
    for entry in experiences_raw:
        if isinstance(entry, dict):
            exp_dicts.append(entry)
        elif isinstance(entry, str):
            exp_dicts.append(parse_experience_entry_to_dict(entry))
        else:
            raise ValueError("Requirement mapper received an invalid experience entry")

    projects_raw = state.get("typed_projects") or state.get("projects_entries") or []
    published_works_raw = state.get("typed_published_works") or state.get("published_works_entries") or []
    case_studies_raw = state.get("typed_case_studies") or state.get("case_studies_entries") or []
    notes_raw = state.get("typed_notes") or state.get("notes_entries") or []

    proj_dicts = [_coerce_asset_record(p, "project") for p in projects_raw]
    pat_dicts: list[dict[str, Any]] = []
    pub_dicts: list[dict[str, Any]] = []
    for work in published_works_raw:
        if isinstance(work, dict) and work.get("asset_type") == "publication":
            pub_dicts.append(_coerce_asset_record(work, "publication"))
        elif isinstance(work, str) and work.lstrip().startswith("--- PUBLICATION ENTRY:"):
            pub_dicts.append(_normalize_asset(work, "publication"))
        elif isinstance(work, dict) and work.get("type") == "publication":
            pub_dicts.append(_coerce_asset_record(work, "publication"))
        else:
            pat_dicts.append(_coerce_asset_record(work, "patent"))
    cs_dicts = [_coerce_asset_record(c, "case_study") for c in case_studies_raw]
    note_dicts = [_coerce_asset_record(n, "note") for n in notes_raw]

    candidates = extract_candidate_evidence_items(
        experiences_raw=exp_dicts,
        projects_raw=proj_dicts,
        patents_raw=pat_dicts,
        case_studies_raw=cs_dicts,
        notes_raw=note_dicts,
        publications_raw=pub_dicts,
    )

    # Role bullets and role-linked case studies get semantic LLM mapping; standalone assets get lexical mapping
    non_role_candidates = [
        item
        for item in candidates
        if item.source_type != "experience" and not (item.source_type == "case_study" and item.parent_role_slug)
    ]
    if non_role_candidates:
        compute_requirement_supports(req_models, non_role_candidates)
    role_candidates = [
        item
        for item in candidates
        if item.source_type == "experience" or (item.source_type == "case_study" and item.parent_role_slug)
    ]
    if role_candidates and req_models:
        role_catalog = build_role_catalog(experiences_raw)
        llm = get_model_for_step("REQUIREMENT_MAPPING", format="json")
        map_roles_to_requirements(llm, req_models, role_candidates, role_catalog)
    assign_redundancy_groups(candidates)

    candidate_dicts = [item.model_dump() for item in candidates]
    logging.info(f"Requirement Mapper: Extracted {len(req_models)} requirements and {len(candidates)} candidate items.")

    return {
        "requirements": req_dicts,
        "candidate_evidence": candidate_dicts,
    }


def _normalize_asset(asset: Any, asset_type: str) -> dict[str, Any]:
    """Normalize a retrieved wiki asset while retaining its page and source metadata."""
    if isinstance(asset, dict):
        return asset
    parsed = parse_asset_entry_to_dict(str(asset), asset_type)
    return parsed


def _is_old_non_anchor_role(
    dates_display: str,
    cutoff_years: int,
    anchor_min_years: int,
    current_year: int,
) -> bool:
    """Return True when a role ended >= cutoff_years ago and is shorter than anchor_min_years."""
    end_yr, start_yr = _extract_role_year_bounds(dates_display)
    if end_yr <= 0 or (current_year - end_yr) < cutoff_years:
        return False
    if start_yr > 0 and (end_yr - start_yr) >= anchor_min_years:
        return False
    return True


def _build_tailored_long_draft(
    state: CVPipelineState,
    selected_items: list[EvidenceItem],
) -> dict[str, Any]:
    """Assemble a structured TailoredLongDraft grouping selected evidence by role/source."""
    grouped: dict[str, list[SynthesizedBullet]] = {}
    titles: dict[str, str] = {}
    for item in selected_items:
        is_role_linked_cs = item.source_type == "case_study" and bool(item.parent_role_slug)
        if item.source_type != "experience" and not is_role_linked_cs:
            continue
        role_key = item.parent_role_slug or item.source_ref.partition("#")[0].removeprefix("wiki/experiences/")
        titles.setdefault(role_key, item.role_or_project)
        grouped.setdefault(role_key, []).append(
            SynthesizedBullet(
                text=item.text,
                covered_requirement_ids=[s.requirement_id for s in item.supports],
                source_refs=[item.source_ref],
                evidence_ids=[item.id],
                is_sole_requirement_support=item.is_sole_requirement_support,
                priority_score=item.priority_score,
            )
        )

    role_catalog = build_role_catalog(state.get("typed_experiences") or state.get("selected_entries") or [])
    ec_policy = getattr(state.get("strategy_metadata"), "earlier_career_policy", None)
    cutoff_years = int(getattr(ec_policy, "cutoff_years_since_end", 15) or 15)
    anchor_min_years = int(getattr(ec_policy, "anchor_tenure_min_years", 5) or 5)
    current_year = datetime.date.today().year

    roles = []
    for role_name, achs in grouped.items():
        dates_display = role_catalog.get(role_name, {}).get("dates_display", "")
        roles.append(
            SynthesizedRole(
                role_slug=role_name,
                title=role_catalog.get(role_name, {}).get("title") or titles[role_name],
                organization=role_catalog.get(role_name, {}).get("organization", ""),
                location=role_catalog.get(role_name, {}).get("location", ""),
                dates_display=dates_display,
                is_old_role=_is_old_non_anchor_role(dates_display, cutoff_years, anchor_min_years, current_year),
                bullets=achs,
            )
        )
    roles.sort(key=lambda r: _extract_role_year_bounds(r.dates_display), reverse=True)
    long_draft = TailoredLongDraft(
        hiring_thesis=str(state.get("target_persona") or ""),
        executive_summary_draft=str(state.get("target_persona") or ""),
        synthesized_roles=roles,
        standalone_projects=[i.text for i in selected_items if i.source_type == "project"][:5],
        standalone_patents_publications=[
            i.text for i in selected_items if i.source_type in {"patent", "publication"}
        ][:5],
        selected_non_role_entities=[
            item.model_dump()
            for item in selected_items
            if item.source_type != "experience" and not (item.source_type == "case_study" and item.parent_role_slug)
        ],
    )
    return long_draft.model_dump()


def _resolve_primary_role_key(role_catalog: dict[str, dict[str, str]]) -> str:
    """Return the wiki/experiences/<slug> key for the most recent role in the catalog."""
    best_slug = ""
    best_bounds = (-1, -1)
    for slug, meta in role_catalog.items():
        bounds = _extract_role_year_bounds(meta.get("dates_display", ""))
        if bounds > best_bounds:
            best_bounds = bounds
            best_slug = slug
    return f"wiki/experiences/{best_slug}" if best_slug else ""


def _ensure_recent_role_continuity(
    manifest: Any,
    cand_models: list[EvidenceItem],
    role_catalog: dict[str, dict[str, str]],
    cutoff_years: int = 15,
) -> None:
    """Ensure every retrieved recent role retains at least 1 bullet so no artificial timeline gap is created."""
    selected_role_keys = {
        item.source_ref.partition("#")[0]
        for item in manifest.selected_evidence
        if item.source_type == "experience"
    }
    current_year = datetime.date.today().year
    for slug, meta in role_catalog.items():
        role_key = f"wiki/experiences/{slug}"
        if role_key in selected_role_keys:
            continue
        end_yr, _ = _extract_role_year_bounds(meta.get("dates_display", ""))
        if end_yr > 0 and (current_year - end_yr) >= cutoff_years:
            continue
        role_cands = [
            c for c in cand_models if c.source_type == "experience" and c.source_ref.partition("#")[0] == role_key
        ]
        if not role_cands:
            continue
        best = max(
            role_cands,
            key=lambda c: (len(c.supports), c.existing_role_score, c.impact_assessment),
        )
        best.selection_status = "selected"
        best.selection_reason = "Retained for recent timeline continuity"
        best.exclusion_reason = ""
        manifest.selected_evidence.append(best)
        manifest.excluded_evidence = [e for e in manifest.excluded_evidence if e.id != best.id]
        manifest.estimated_selected_words += best.estimated_words
        selected_role_keys.add(role_key)


_NON_IC_MARKERS: tuple[str, ...] = (
    "executive capital funding",
    "capital funding",
    "c-level",
    "direct reports",
    "vendor contractors",
    "hiring practices",
)
_HANDS_ON_IC_MARKERS: tuple[str, ...] = (
    "built ",
    "implemented",
    "developed",
    "engineered",
    "dead-letter",
    "exponential backoff",
    "secret scanning",
    "ci/cd",
    "kafka",
    "microservice",
)


def _calibrate_candidates_for_career_stream(cand_models: list[EvidenceItem], career_stream: str) -> None:
    """Calibrate candidate scores so IC roles prioritize hands-on delivery over executive funding/headcount."""
    if career_stream != "professional_ic":
        return
    for item in cand_models:
        if item.source_type != "experience":
            continue
        lower = item.text.lower()
        if any(marker in lower for marker in _NON_IC_MARKERS):
            item.existing_role_score = max(0.05, item.existing_role_score - 0.35)
            for support in item.supports:
                support.relevance_score = round(support.relevance_score * 0.7, 4)
        elif any(marker in lower for marker in _HANDS_ON_IC_MARKERS):
            item.existing_role_score = min(1.0, item.existing_role_score + 0.15)


def node_evidence_selector(state: CVPipelineState) -> dict[str, Any]:
    """Node: Optimize marginal coverage, generate SelectionManifest, and prepare TailoredLongDraft for Drafter."""
    logging.info("--- NODE S2: EVIDENCE SELECTOR ---")
    if "requirements" not in state or "candidate_evidence" not in state:
        raise ValueError("Evidence selector requires requirements and candidate evidence")
    req_models, excluded_inline = _filter_eligible_requirements(state["requirements"])
    if not req_models:
        raise ValueError("Evidence selector requires at least one quote-verified eligible requirement.")
    cand_models = [EvidenceItem.model_validate(c) for c in state["candidate_evidence"]]
    _calibrate_candidates_for_career_stream(cand_models, str(state.get("career_stream") or ""))

    raw_config = get_coverage_selection_config()
    strategy_meta = state.get("strategy_metadata")
    page_budget = int(getattr(strategy_meta, "max_pages", raw_config.get("TARGET_PAGE_BUDGET", 2)) or 2)
    ec_policy = getattr(strategy_meta, "earlier_career_policy", None)
    cutoff_years = int(getattr(ec_policy, "cutoff_years_since_end", 15) or 15)
    default_words = 380 if page_budget == 1 else (1150 if page_budget >= 3 else 700)
    content_budget = int(raw_config.get("CONTENT_BUDGET_WORDS", default_words))
    if page_budget == 1 and content_budget > 500:
        content_budget = 380
    elif page_budget >= 3 and content_budget < 900:
        content_budget = 1150

    role_catalog = build_role_catalog(state.get("selected_entries") or [])
    max_primary = 4 if page_budget == 1 else (6 if page_budget >= 3 else 5)
    max_secondary = 3 if page_budget == 1 else 4

    selection_config = SelectionConfig(
        target_page_budget=max(1, min(3, page_budget)),
        content_budget_words=content_budget,
        alpha_marginal_coverage=float(raw_config.get("ALPHA_MARGINAL_COVERAGE", 0.50)),
        beta_evidence_quality=float(raw_config.get("BETA_EVIDENCE_QUALITY", 0.30)),
        gamma_role_calibration=float(raw_config.get("GAMMA_ROLE_CALIBRATION", 0.20)),
        redundancy_penalty_multiplier=float(raw_config.get("REDUNDANCY_PENALTY", 0.60)),
        min_essential_coverage_ratio=float(raw_config.get("MIN_ESSENTIAL_COVERAGE", 0.85)),
        max_bullets_primary_role=max_primary,
        max_bullets_secondary_role=max_secondary,
        primary_role_key=_resolve_primary_role_key(role_catalog),
    )

    manifest = optimize_evidence_selection(req_models, cand_models, selection_config)
    _ensure_recent_role_continuity(manifest, cand_models, role_catalog, cutoff_years=cutoff_years)
    manifest_dict = manifest.model_dump()
    excluded_records = [
        item for item in (state.get("excluded_unverified_requirements") or []) if isinstance(item, dict)
    ]
    if not excluded_records and excluded_inline:
        excluded_records = [
            {
                "id": item.get("id"),
                "text": item.get("text"),
                "source_quote_status": item.get("source_quote_status", "unmatched_quote"),
            }
            for item in excluded_inline
        ]
    manifest_dict["excluded_unverified_requirements"] = excluded_records
    long_draft_dict = _build_tailored_long_draft(state, manifest.selected_evidence)

    logging.info(
        f"Evidence Selector: Selected {len(manifest.selected_evidence)} items "
        f"({manifest.estimated_selected_words} words). "
        f"Total coverage: {manifest.coverage_summary.get('total_coverage', 0):.1%}"
    )

    return {
        "selection_manifest": manifest_dict,
        "long_draft": long_draft_dict,
    }
