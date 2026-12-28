"""Deterministic validation for evidence references in structured CV claims."""

import re
from typing import Any

from schemas.cv_models import CompressionDecision, StructuredCVDocument


def validate_selected_evidence_catalog(selected_evidence: list[dict[str, object]]) -> set[str]:
    """Require unique selected evidence IDs with a wiki record and, for experiences, raw source files."""
    if not selected_evidence:
        raise ValueError("No selected source-backed evidence is available for CV generation.")
    evidence_ids: set[str] = set()
    for item in selected_evidence:
        evidence_id = str(item.get("id") or "")
        source_ref = str(item.get("source_ref") or "")
        source_type = str(item.get("source_type") or "experience")
        source_files = item.get("source_files")
        if not evidence_id or evidence_id in evidence_ids:
            raise ValueError(f"Selected evidence ID is missing or duplicated: {evidence_id or '<empty>'}.")
        has_source_files = isinstance(source_files, list) and bool(source_files)
        if not source_ref or (source_type == "experience" and not has_source_files):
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
    source_slugs: set[str] = set()
    for evidence_id in cited_ids:
        item = evidence_by_id.get(evidence_id)
        if not item:
            continue
        parent_slug = str(item.get("parent_role_slug") or "").strip().removeprefix("wiki/experiences/").removesuffix(".md")
        if parent_slug:
            source_slugs.add(parent_slug)
            continue
        match = re.match(r"^wiki/experiences/([^/#]+)(?:#|$)", str(item.get("source_ref", "")))
        if match:
            source_slugs.add(match.group(1).removesuffix(".md"))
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


_ClaimKey = tuple[str, frozenset[str]]


def _normalize_metric_token(token: str) -> str:
    """Normalize currency/comma/suffix formatting so equivalent numbers (e.g. 2,000,000 and 2M) match."""
    cleaned = token.replace(",", "").lstrip("$").lower()
    multipliers = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}
    if cleaned and cleaned[-1] in multipliers and not cleaned.endswith("%"):
        try:
            scaled = float(cleaned[:-1]) * multipliers[cleaned[-1]]
            return str(int(scaled)) if scaled.is_integer() else str(scaled)
        except ValueError:
            pass
    return cleaned


_RANGE_SUFFIX_RE = re.compile(
    r"(?<!\w)(\$?\d+(?:[.,]\d+)?)(\s*(?:-|–|—|to)\s*)(\$?\d+(?:[.,]\d+)?)([%kKmMbB])(?!\w)"
)


def _expand_range_affixes(text: str) -> str:
    """Propagate shared trailing range units (e.g. '94.1-97.5%' -> '94.1%-97.5%') before extraction."""
    return _RANGE_SUFFIX_RE.sub(r"\1\4\2\3\4", text)


def _extract_metric_tokens(text: str) -> set[str]:
    """Extract normalized numeric/percentage/currency tokens from claim text."""
    expanded = _expand_range_affixes(text)
    raw_tokens = re.findall(r"(?<!\w)\$?\d+(?:[.,]\d+)*%?[kKmMbB]?(?!\w)", expanded)
    return {_normalize_metric_token(token) for token in raw_tokens}


def validate_bullet_factual_entailment(
    cv: StructuredCVDocument,
    selected_evidence: list[dict[str, Any]],
) -> None:
    """Ensure role bullets do not introduce numeric metrics absent from their cited EvidenceItems."""
    evidence_text_by_id = {
        str(item.get("id")): str(item.get("text") or "")
        for item in selected_evidence
        if item.get("id") and item.get("text")
    }
    if not evidence_text_by_id:
        return
    roles = [*cv.experience_roles, *cv.earlier_career_roles]
    for role in roles:
        for index, bullet in enumerate(role.bullets):
            cited_ids = role.bullet_evidence_ids[index] if index < len(role.bullet_evidence_ids) else []
            source_texts = [evidence_text_by_id[eid] for eid in cited_ids if eid in evidence_text_by_id]
            if not source_texts:
                continue
            source_metrics = _extract_metric_tokens(" ".join(source_texts))
            bullet_metrics = _extract_metric_tokens(bullet)
            ungrounded = sorted(bullet_metrics - source_metrics)
            if ungrounded:
                raise ValueError(
                    f"Role '{role.title}' bullet {index + 1} introduces ungrounded numeric metrics: "
                    f"{', '.join(ungrounded)}."
                )


def validate_non_role_provenance(
    cv: StructuredCVDocument,
    long_draft: dict[str, Any] | None,
) -> None:
    """Verify selected projects and patents match selected_non_role_entities when long_draft is present."""
    if not isinstance(long_draft, dict) or "selected_non_role_entities" not in long_draft:
        return
    entities = [item for item in long_draft.get("selected_non_role_entities", []) if isinstance(item, dict)]
    allowed_projects = {
        str(item.get("role_or_project") or "").strip().lower()
        for item in entities
        if item.get("source_type") == "project"
    }
    allowed_patents = {
        str(item.get("role_or_project") or "").strip().lower()
        for item in entities
        if item.get("source_type") in {"patent", "publication"}
    }
    for proj in cv.selected_projects:
        if proj.title.strip().lower() not in allowed_projects:
            raise ValueError(f"Project '{proj.title}' is not present in selected wiki evidence.")
    for pat in cv.patents_and_publications:
        if pat.title.strip().lower() not in allowed_patents:
            raise ValueError(f"Patent/publication '{pat.title}' is not present in selected wiki evidence.")


def validate_compression_manifest(before: StructuredCVDocument, after: StructuredCVDocument) -> None:
    """Require the compression report to account for every input and output role bullet."""
    input_entries = _collect_bullet_entries(before)
    output_entries = _collect_bullet_entries(after)
    input_by_text = _index_entries_by_text(input_entries)
    output_keys = set(output_entries)

    reported_inputs: list[_ClaimKey] = []
    reported_outputs: set[_ClaimKey] = set()
    for decision in after.compression_manifest:
        matched_inputs = _match_decision_inputs(decision, input_entries, input_by_text)
        reported_inputs.extend(matched_inputs)
        if decision.action == "omitted":
            if decision.resulting_claim:
                raise ValueError("An omitted compression claim cannot include a resulting claim.")
            if not decision.reason.strip():
                raise ValueError("Every omitted compression claim must include a reason.")
            continue
        if not decision.resulting_claim.strip():
            raise ValueError("Retained or combined compression decisions require a resulting claim.")
        out_key: _ClaimKey = (decision.resulting_claim, frozenset(decision.evidence_ids))
        if out_key not in output_entries:
            raise ValueError("Compression decision evidence IDs do not match its resulting claim.")
        reported_outputs.add(out_key)

    if sorted(reported_inputs, key=_sort_claim_key) != sorted(input_entries, key=_sort_claim_key):
        raise ValueError("Compression manifest does not account for every input achievement bullet exactly once.")
    if output_keys != reported_outputs:
        raise ValueError("Compression manifest does not account for every output achievement bullet.")


def _sort_claim_key(key: _ClaimKey) -> tuple[str, tuple[str, ...]]:
    """Deterministic sort key for claim identity tuples."""
    return (key[0], tuple(sorted(key[1])))


def _collect_bullet_entries(cv: StructuredCVDocument) -> dict[_ClaimKey, frozenset[str]]:
    """Collect role bullets keyed by (claim_text, frozenset(evidence_ids))."""
    entries: dict[_ClaimKey, frozenset[str]] = {}
    seen_texts: set[str] = set()
    roles = [*cv.experience_roles, *cv.earlier_career_roles]
    for role in roles:
        for index, bullet in enumerate(role.bullets):
            raw_ids = role.bullet_evidence_ids[index] if index < len(role.bullet_evidence_ids) else []
            ev_ids = frozenset(raw_ids)
            key: _ClaimKey = (bullet, ev_ids)
            if key in entries or (bullet in seen_texts and not ev_ids):
                raise ValueError("Compression manifest contains ambiguous duplicate role claims.")
            seen_texts.add(bullet)
            entries[key] = ev_ids
    return entries


def _index_entries_by_text(entries: dict[_ClaimKey, frozenset[str]]) -> dict[str, list[_ClaimKey]]:
    """Group claim keys by text for combined-claim lookup."""
    by_text: dict[str, list[_ClaimKey]] = {}
    for key in entries:
        by_text.setdefault(key[0], []).append(key)
    return by_text


def _match_decision_inputs(
    decision: CompressionDecision,
    input_entries: dict[_ClaimKey, frozenset[str]],
    input_by_text: dict[str, list[_ClaimKey]],
) -> list[_ClaimKey]:
    """Resolve the exact input claim keys covered by one CompressionDecision."""
    decision_ids = frozenset(decision.evidence_ids)
    matched: list[_ClaimKey] = []
    for claim in decision.original_claims:
        exact_key: _ClaimKey = (claim, decision_ids)
        if exact_key in input_entries:
            matched.append(exact_key)
            continue
        candidates = input_by_text.get(claim, [])
        if len(candidates) > 1:
            raise ValueError("Compression manifest contains ambiguous duplicate role claims.")
        if len(candidates) == 1:
            matched.append(candidates[0])
    combined_ids = frozenset().union(*(input_entries[key] for key in matched)) if matched else frozenset()
    if len(matched) != len(decision.original_claims) or combined_ids != decision_ids:
        raise ValueError("Compression decision evidence IDs do not match its original claims.")
    return matched
