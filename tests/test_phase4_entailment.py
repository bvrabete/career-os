"""Phase 4 red-first tests for factual entailment and non-role provenance in node_evidence_validator."""

import pytest

from generation.evidence_nodes import node_evidence_validator
from schemas.cv_models import (
    CVRoleEntry,
    PatentOrPublicationItem,
    ProjectItem,
    StructuredCVDocument,
)


def _base_state(bullets: list[str], source_text: str, extra: dict | None = None) -> dict:
    entries = [
        "--- CAREER ENTRY: role-a.md ---\n"
        "---\ntitle: Staff Engineer\norganization: Acme\nlocation: Amsterdam\n"
        "dates:\n  start: '2022-01-01'\n  end: Present\n---\n"
        f"- {source_text}\n"
    ]
    selected = [
        {
            "id": "ev_a1",
            "source_ref": "wiki/experiences/role-a#achievement-1",
            "source_files": ["raw/cv.pdf"],
            "source_type": "experience",
            "role_or_project": "Staff Engineer",
            "text": source_text,
        }
    ]
    cv = StructuredCVDocument(
        experience_roles=[
            CVRoleEntry(
                title="Staff Engineer",
                organization="Acme",
                location="Amsterdam",
                dates_display="2022-01-01 - Present",
                bullets=bullets,
                bullet_evidence_ids=[["ev_a1"] for _ in bullets],
            )
        ]
    )
    state = {
        "structured_cv": cv.model_dump(),
        "selected_entries": entries,
        "selection_manifest": {"selected_evidence": selected},
    }
    if extra:
        state.update(extra)
    return state


def test_evidence_validator_rejects_altered_metric_in_bullet() -> None:
    """Factual entailment gate must reject bullets that alter or invent numeric metrics."""
    state = _base_state(
        bullets=["Reduced PostgreSQL p95 latency by 90% across billing APIs."],
        source_text="Reduced PostgreSQL p95 latency by 40% across billing APIs.",
    )
    with pytest.raises(ValueError, match="ungrounded numeric"):
        node_evidence_validator(state)


def test_evidence_validator_allows_condensed_phrasing_with_preserved_metrics() -> None:
    """Light condensing that preserves exact source metrics (including 2,000,000 -> 2M) must pass."""
    state = _base_state(
        bullets=["Cut PostgreSQL p95 latency by 40% and secured EUR 2M funding."],
        source_text="Reduced PostgreSQL p95 query latency by 40% and secured EUR 2,000,000 in capital funding.",
    )
    result = node_evidence_validator(state)
    assert result["evidence_validation"]["status"] == "role_bullet_provenance_passed"


def test_evidence_validator_rejects_unselected_project_or_patent() -> None:
    """Non-role lock-in must block projects or patents not present in selected_non_role_entities."""
    state = _base_state(
        bullets=["Reduced PostgreSQL p95 latency by 40%."],
        source_text="Reduced PostgreSQL p95 latency by 40%.",
        extra={
            "long_draft": {
                "selected_non_role_entities": [
                    {
                        "id": "ev_proj_1",
                        "source_ref": "wiki/projects/real-oss#description",
                        "source_type": "project",
                        "role_or_project": "Real OSS",
                        "text": "Built open-source CLI.",
                    }
                ]
            }
        },
    )
    cv = StructuredCVDocument.model_validate(state["structured_cv"])
    cv.selected_projects = [ProjectItem(title="Invented Project", description="Hallucinated project.")]
    state["structured_cv"] = cv.model_dump()

    with pytest.raises(ValueError, match="selected wiki evidence"):
        node_evidence_validator(state)

    cv.selected_projects = [ProjectItem(title="Real OSS", description="Built open-source CLI.")]
    cv.patents_and_publications = [PatentOrPublicationItem(title="Invented Patent", year="2025")]
    state["structured_cv"] = cv.model_dump()

    with pytest.raises(ValueError, match="selected wiki evidence"):
        node_evidence_validator(state)


def test_evidence_validator_accepts_selected_publication() -> None:
    """Provenance validation must accept publications present in selected_non_role_entities."""
    state = _base_state(
        bullets=["Reduced PostgreSQL p95 latency by 40%."],
        source_text="Reduced PostgreSQL p95 latency by 40%.",
        extra={
            "long_draft": {
                "selected_non_role_entities": [
                    {
                        "id": "ev_pub_1",
                        "source_ref": "wiki/publications/thin-layer.md#abstract",
                        "source_type": "publication",
                        "role_or_project": "Thin Translation Layer for Multi OS Kernel Development",
                        "text": "Header-only kernel abstraction for Linux and FreeBSD.",
                    }
                ]
            }
        },
    )
    cv = StructuredCVDocument.model_validate(state["structured_cv"])
    cv.patents_and_publications = [
        PatentOrPublicationItem(
            title="Thin Translation Layer for Multi OS Kernel Development",
            year="2009",
        )
    ]
    state["structured_cv"] = cv.model_dump()

    result = node_evidence_validator(state)
    assert result["evidence_validation"]["status"] == "role_bullet_provenance_passed"
