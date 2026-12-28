"""Deterministic evidence validation node for the CV generation graph."""

import logging
from typing import Any

from generation.claim_validation import (
    canonicalize_role_metadata,
    validate_bullet_factual_entailment,
    validate_cv_bullet_evidence,
    validate_non_role_provenance,
    validate_selected_evidence_catalog,
)
from generation.evidence_mapping import build_role_catalog
from generation.state import CVPipelineState
from schemas.cv_models import StructuredCVDocument

logger = logging.getLogger(__name__)


def node_evidence_validator(state: CVPipelineState) -> dict[str, Any]:
    """Block export unless selected wiki evidence and every role bullet have valid provenance."""
    logger.info("--- NODE F: EVIDENCE VALIDATOR ---")
    raw_manifest = state.get("selection_manifest") or {}
    selected = raw_manifest.get("selected_evidence", [])
    selected_ids = validate_selected_evidence_catalog(selected)
    raw_cv = state.get("structured_cv")
    if not isinstance(raw_cv, dict):
        raise ValueError("Structured CV is missing before evidence validation.")
    cv_doc = StructuredCVDocument.model_validate(raw_cv)
    validate_cv_bullet_evidence(cv_doc, selected_ids)
    validate_bullet_factual_entailment(cv_doc, selected)
    validate_non_role_provenance(cv_doc, state.get("long_draft"))
    entries = state.get("typed_experiences") or state.get("selected_entries") or []
    role_catalog = build_role_catalog(entries)
    canonical = canonicalize_role_metadata(cv_doc, selected, role_catalog)
    if canonical != cv_doc:
        raise ValueError("CV role metadata does not match canonical source records.")
    roles = [*cv_doc.experience_roles, *cv_doc.earlier_career_roles]
    validation = {
        "status": "role_bullet_provenance_passed",
        "scope": "experience and earlier-career bullet IDs, numeric entailment, and selected non-role projects/patents",
        "selected_evidence_count": len(selected_ids),
        "role_bullet_count": sum(len(role.bullets) for role in roles),
        "checked_reference_count": sum(len(group) for role in roles for group in role.bullet_evidence_ids),
    }
    return {"structured_cv": cv_doc.model_dump(), "evidence_validation": validation}
