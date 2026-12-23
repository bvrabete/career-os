"""Marginal coverage optimization engine for evidence selection in CareerOS."""

import logging
import math
import re
import uuid

from generation.state import EvidenceItem, JobRequirement, SelectionConfig, SelectionManifest


def optimize_evidence_selection(
    requirements: list[JobRequirement],
    candidates: list[EvidenceItem],
    config: SelectionConfig | None = None,
) -> SelectionManifest:
    """Greedy knapsack optimization maximizing marginal requirement coverage within word budget constraints."""
    if config is None:
        config = SelectionConfig()

    run_id = f"sel_{uuid.uuid4().hex[:8]}"

    if not requirements or not candidates:
        logging.info("Empty requirements or candidates passed to evidence selection. Returning default manifest.")
        return SelectionManifest(
            run_id=run_id,
            content_budget_words=config.content_budget_words,
            requirements=requirements,
            excluded_evidence=candidates,
            selection_config=config,
        )

    selected: list[EvidenceItem] = []
    remaining_candidates, excluded = _partition_supported_candidates(candidates)
    requirement_coverage_counts: dict[str, int] = {req.id: 0 for req in requirements}
    direct_coverage_counts: dict[str, int] = {req.id: 0 for req in requirements}
    group_counts: dict[str, int] = {}
    role_counts: dict[str, int] = {}
    primary_role = config.primary_role_key or _infer_primary_role_key(remaining_candidates)
    current_words = 0

    while remaining_candidates and current_words < config.content_budget_words:
        best_item, best_utility, best_idx = _find_best_candidate(
            remaining_candidates,
            requirements,
            requirement_coverage_counts,
            group_counts,
            role_counts,
            primary_role,
            config,
            direct_coverage_counts=direct_coverage_counts,
        )

        if best_item is None or best_utility <= 0.05:
            # No candidate offers positive marginal utility
            break

        # Check if adding best_item exceeds budget
        if current_words + best_item.estimated_words > config.content_budget_words + 50 and selected:

            best_item.selection_status = "excluded"
            best_item.exclusion_reason = f"Word budget reached ({current_words}/{config.content_budget_words} words)"
            excluded.append(best_item)
            remaining_candidates.pop(best_idx)
            continue

        # Accept best_item
        best_item.selection_status = "selected"
        best_item.priority_score = round(best_utility, 4)
        best_item.selection_reason = f"Selected for marginal coverage utility {best_utility:.3f}"
        selected.append(best_item)
        remaining_candidates.pop(best_idx)

        current_words += best_item.estimated_words
        _update_coverage_state(
            best_item,
            requirement_coverage_counts,
            group_counts,
            role_counts,
            requirements=requirements,
            direct_coverage_counts=direct_coverage_counts,
        )

    essential_sole_reqs = {
        req.id
        for req in requirements
        if req.priority == "essential" and requirement_coverage_counts.get(req.id, 0) == 1
    }
    sole_support_ids: list[str] = []
    for item in selected:
        if any(s.requirement_id in essential_sole_reqs for s in item.supports):
            item.is_sole_requirement_support = True
            sole_support_ids.append(item.id)

    # Process remaining unselected candidates
    for item in remaining_candidates:
        item.selection_status = "excluded"
        item.exclusion_reason = (
            "No matching job-requirement support"
            if not item.supports
            else "Lower marginal coverage utility or budget limit"
        )
        excluded.append(item)

    uncovered = [req for req in requirements if requirement_coverage_counts.get(req.id, 0) == 0]
    coverage_summary = _compute_coverage_summary(requirements, requirement_coverage_counts)

    return SelectionManifest(
        run_id=run_id,
        content_budget_words=config.content_budget_words,
        estimated_selected_words=current_words,
        requirements=requirements,
        selected_evidence=selected,
        uncovered_requirements=uncovered,
        excluded_evidence=excluded,
        sole_support_evidence_ids=sole_support_ids,
        coverage_summary=coverage_summary,
        selection_config=config,
    )


def _partition_supported_candidates(
    candidates: list[EvidenceItem],
) -> tuple[list[EvidenceItem], list[EvidenceItem]]:
    """Exclude evidence with no mapped job-requirement support before optimization."""
    supported: list[EvidenceItem] = []
    excluded: list[EvidenceItem] = []
    for item in candidates:
        if item.supports:
            supported.append(item)
            continue
        item.selection_status = "excluded"
        item.exclusion_reason = "No matching job-requirement support"
        excluded.append(item)
    return supported, excluded


def _role_key(item: EvidenceItem) -> str:
    """Return canonical role key for experience items, or empty string for non-role assets."""
    if item.source_type != "experience":
        return ""
    return item.source_ref.partition("#")[0]


def _infer_primary_role_key(candidates: list[EvidenceItem]) -> str:
    """Infer the primary role key from the first experience candidate when not configured."""
    for item in candidates:
        key = _role_key(item)
        if key:
            return key
    return ""


def _is_role_capped(
    item: EvidenceItem,
    role_counts: dict[str, int],
    primary_role: str,
    config: SelectionConfig,
) -> bool:
    """Return True when an experience item's role has already reached its per-role bullet cap."""
    key = _role_key(item)
    if not key:
        return False
    cap = config.max_bullets_primary_role if key == primary_role else config.max_bullets_secondary_role
    return cap is not None and role_counts.get(key, 0) >= cap


def _has_direct_keyword_hit(text: str, req: JobRequirement) -> bool:
    """Return True when evidence text directly contains at least one of the requirement's keywords."""
    lowered = text.lower()
    for raw_kw in req.keywords:
        kw = raw_kw.strip().lower()
        if len(kw) < 2:
            continue
        if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", lowered):
            return True
    return False


def _find_best_candidate(
    candidates: list[EvidenceItem],
    requirements: list[JobRequirement],
    requirement_coverage_counts: dict[str, int],
    group_counts: dict[str, int],
    role_counts: dict[str, int],
    primary_role: str,
    config: SelectionConfig,
    direct_coverage_counts: dict[str, int] | None = None,
) -> tuple[EvidenceItem | None, float, int]:
    """Identify candidate offering highest marginal utility density within per-role caps."""
    best_item: EvidenceItem | None = None
    best_utility = -1.0
    best_idx = -1

    for idx, item in enumerate(candidates):
        if _is_role_capped(item, role_counts, primary_role, config):
            continue
        utility = calculate_marginal_utility(
            item,
            requirements,
            requirement_coverage_counts,
            group_counts,
            config,
            direct_coverage_counts=direct_coverage_counts,
        )
        words_denom = max(15, item.estimated_words)
        utility_density = utility / math.sqrt(words_denom / 25.0)

        if utility_density > best_utility:
            best_utility = utility_density
            best_item = item
            best_idx = idx

    return best_item, best_utility, best_idx


def calculate_marginal_utility(
    item: EvidenceItem,
    requirements: list[JobRequirement],
    requirement_coverage_counts: dict[str, int],
    group_counts: dict[str, int],
    config: SelectionConfig,
    direct_coverage_counts: dict[str, int] | None = None,
) -> float:
    """Calculate marginal utility U(e | S) = alpha*DeltaCoverage + beta*Quality + gamma*RoleScore - RedundancyPenalty."""
    if not item.supports:
        return 0.0

    req_map = {req.id: req for req in requirements}
    marginal_coverage = 0.0

    for support in item.supports:
        req = req_map.get(support.requirement_id)
        if not req:
            continue
        curr_count = requirement_coverage_counts.get(req.id, 0)
        needs_direct = (
            direct_coverage_counts is not None
            and direct_coverage_counts.get(req.id, 0) == 0
            and _has_direct_keyword_hit(item.text, req)
        )
        diminishing_factor = 1.0 if (curr_count == 0 or needs_direct) else (0.4 if curr_count == 1 else 0.1)
        marginal_coverage += support.relevance_score * req.weight * diminishing_factor

    quality_score = item.impact_assessment
    role_score = item.existing_role_score

    # Redundancy penalty if group already represented
    prev_group_count = group_counts.get(item.redundancy_group, 0)
    penalty = 0.0
    if prev_group_count > 0 and item.redundancy_group != "general":
        penalty = config.redundancy_penalty_multiplier * (0.25 * prev_group_count)

    utility = (
        config.alpha_marginal_coverage * marginal_coverage
        + config.beta_evidence_quality * quality_score
        + config.gamma_role_calibration * role_score
        - penalty
    )
    return max(0.0, utility)


def _update_coverage_state(
    item: EvidenceItem,
    requirement_coverage_counts: dict[str, int],
    group_counts: dict[str, int],
    role_counts: dict[str, int],
    requirements: list[JobRequirement] | None = None,
    direct_coverage_counts: dict[str, int] | None = None,
) -> None:
    """Update requirement coverage counts, group counts, and per-role counts after selecting an item."""
    req_map = {req.id: req for req in (requirements or [])}
    for support in item.supports:
        req_id = support.requirement_id
        requirement_coverage_counts[req_id] = requirement_coverage_counts.get(req_id, 0) + 1
        req = req_map.get(req_id)
        if direct_coverage_counts is not None and req is not None and _has_direct_keyword_hit(item.text, req):
            direct_coverage_counts[req_id] = direct_coverage_counts.get(req_id, 0) + 1

    if item.redundancy_group:
        group_counts[item.redundancy_group] = group_counts.get(item.redundancy_group, 0) + 1

    key = _role_key(item)
    if key:
        role_counts[key] = role_counts.get(key, 0) + 1


def _compute_coverage_summary(
    requirements: list[JobRequirement],
    requirement_coverage_counts: dict[str, int],
) -> dict[str, float]:
    """Compute overall requirement coverage percentages."""
    total_reqs = len(requirements)
    if total_reqs == 0:
        return {"total_coverage": 1.0, "essential_coverage": 1.0}

    covered_count = sum(1 for req in requirements if requirement_coverage_counts.get(req.id, 0) > 0)

    essential_reqs = [req for req in requirements if req.priority == "essential"]
    covered_essential = sum(1 for req in essential_reqs if requirement_coverage_counts.get(req.id, 0) > 0)
    essential_ratio = (covered_essential / len(essential_reqs)) if essential_reqs else 1.0

    return {
        "total_coverage": round(covered_count / total_reqs, 3),
        "essential_coverage": round(essential_ratio, 3),
        "covered_requirements_count": covered_count,
        "total_requirements_count": total_reqs,
    }
