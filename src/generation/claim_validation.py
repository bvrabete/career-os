"""Deterministic validation for evidence references in structured CV claims."""

import re
from typing import Any

from schemas.cv_models import CompressionDecision, StructuredCVDocument


def validate_selected_evidence_catalog(selected_evidence: list[dict[str, object]]) -> set[str]:
    """Require unique selected evidence IDs with a wiki record and raw source file."""
    if not selected_evidence:
        raise ValueError("No selected source-backed evidence is available for CV generation.")
    evidence_ids: set[str] = set()
    for item in selected_evidence:
        evidence_id = str(item.get("id") or "")
        source_ref = str(item.get("source_ref") or "")
        source_files = item.get("source_files")
        if not evidence_id or evidence_id in evidence_ids:
            raise ValueError(f"Selected evidence ID is missing or duplicated: {evidence_id or '<empty>'}.")
        if not source_ref or not isinstance(source_files, list) or not source_files:
            raise ValueError(f"Evidence '{evidence_id}' is missing its wiki reference or raw source file.")
        evidence_ids.add(evidence_id)
    return evidence_ids


def validate_cv_bullet_evidence(cv: StructuredCVDocument, allowed_ids: set[str]) -> None:
    """Require every role achievement bullet to reference retrieved evidence IDs."""
    roles = [*cv.experience_roles, *cv.earlier_career_roles]
    for role in roles:
        if len(role.bullet_evidence_ids) != len(role.bullets):
            raise ValueError(
                f"Role '{role.title}' has {len(role.bullets)} bullets but "
                f"{len(role.bullet_evidence_ids)} evidence-reference groups."
            )
        for index, evidence_ids in enumerate(role.bullet_evidence_ids, start=1):
            if not evidence_ids:
                raise ValueError(f"Role '{role.title}' bullet {index} has no evidence reference.")
            unknown_ids = sorted(set(evidence_ids) - allowed_ids)
            if unknown_ids:
                raise ValueError(
                    f"Role '{role.title}' bullet {index} references unavailable evidence IDs: {', '.join(unknown_ids)}."
                )
    for decision in cv.compression_manifest:
        unknown_ids = sorted(set(decision.evidence_ids) - allowed_ids)
        if unknown_ids:
            raise ValueError(f"Compression manifest references unavailable evidence IDs: {', '.join(unknown_ids)}.")


def canonicalize_role_metadata(
    cv: StructuredCVDocument,
    selected_evidence: list[dict[str, Any]],
    role_catalog: dict[str, dict[str, str]],
) -> StructuredCVDocument:
    """Replace generated role identity fields with metadata from its cited source role."""
    evidence_by_id = {str(item.get("id")): item for item in selected_evidence if item.get("id")}
    roles = [_canonicalize_role(role, evidence_by_id, role_catalog) for role in cv.experience_roles]
    earlier_roles = [_canonicalize_role(role, evidence_by_id, role_catalog) for role in cv.earlier_career_roles]
    return cv.model_copy(update={"experience_roles": roles, "earlier_career_roles": earlier_roles})


def _canonicalize_role(
    role: Any,
    evidence_by_id: dict[str, dict[str, Any]],
    role_catalog: dict[str, dict[str, str]],
) -> Any:
    """Resolve one output role from cited experience evidence or an exact source title."""
    cited_ids = {evidence_id for group in role.bullet_evidence_ids for evidence_id in group}
    source_slugs = {
        match.group(1)
        for evidence_id in cited_ids
        if evidence_id in evidence_by_id
        and (match := re.match(r"^wiki/experiences/([^/#]+)(?:#|$)", str(evidence_by_id[evidence_id].get("source_ref", ""))))
    }
    if len(source_slugs) > 1:
        raise ValueError(f"Role '{role.title}' cites experience evidence from multiple source roles.")
    if source_slugs:
        source = role_catalog.get(next(iter(source_slugs)))
    else:
        matches = [item for item in role_catalog.values() if item.get("title") == role.title]
        source = matches[0] if len(matches) == 1 else None
    if source is None:
        raise ValueError(f"Role '{role.title}' cannot be matched to one canonical source role.")
    return role.model_copy(
        update={
            "title": source["title"],
            "organization": source["organization"],
            "location": source["location"],
            "dates_display": source["dates_display"],
            "employment_type": source["employment_type"],
        }
    )


def validate_compression_manifest(before: StructuredCVDocument, after: StructuredCVDocument) -> None:
    """Require the compression report to account for every input and output role bullet."""
    input_bullets = _role_bullets(before)
    input_refs = _role_bullet_evidence(before)
    output_refs = _role_bullet_evidence(after)
    output_bullets = set(output_refs)
    reported_inputs: list[str] = []
    reported_outputs: set[str] = set()
    for decision in after.compression_manifest:
        reported_inputs.extend(decision.original_claims)
        _validate_compression_decision_evidence(decision, input_refs, output_refs)
        if decision.action == "omitted":
            if decision.resulting_claim:
                raise ValueError("An omitted compression claim cannot include a resulting claim.")
            if not decision.reason.strip():
                raise ValueError("Every omitted compression claim must include a reason.")
        else:
            if not decision.resulting_claim.strip():
                raise ValueError("Retained or combined compression decisions require a resulting claim.")
            reported_outputs.add(decision.resulting_claim)
    if sorted(input_bullets) != sorted(reported_inputs):
        raise ValueError("Compression manifest does not account for every input achievement bullet exactly once.")
    if output_bullets != reported_outputs:
        raise ValueError("Compression manifest does not account for every output achievement bullet.")


def _role_bullets(cv: StructuredCVDocument) -> list[str]:
    """Flatten role bullet text for manifest reconciliation."""
    roles = [*cv.experience_roles, *cv.earlier_career_roles]
    return [bullet for role in roles for bullet in role.bullets]


def _role_bullet_evidence(cv: StructuredCVDocument) -> dict[str, set[str]]:
    """Collect role-bullet evidence IDs by exact claim text."""
    refs: dict[str, set[str]] = {}
    roles = [*cv.experience_roles, *cv.earlier_career_roles]
    for role in roles:
        for index, bullet in enumerate(role.bullets):
            evidence_ids = role.bullet_evidence_ids[index] if index < len(role.bullet_evidence_ids) else []
            if bullet in refs:
                raise ValueError("Compression manifest contains ambiguous duplicate role claims.")
            refs[bullet] = set(evidence_ids)
    return refs


def _validate_compression_decision_evidence(
    decision: CompressionDecision,
    input_refs: dict[str, set[str]],
    output_refs: dict[str, set[str]],
) -> None:
    """Ensure compression decisions preserve evidence IDs for retained and omitted claims."""
    input_ids = set().union(*(input_refs.get(claim, set()) for claim in decision.original_claims))
    if set(decision.evidence_ids) != input_ids:
        raise ValueError("Compression decision evidence IDs do not match its original claims.")
    if decision.action == "omitted":
        return
    output_ids = output_refs.get(decision.resulting_claim, set())
    if output_ids != input_ids:
        raise ValueError("Compression decision evidence IDs do not match its resulting claim.")
