"""Deterministic eval checks using the fictional CareerOS wiki snapshot."""

import json
from pathlib import Path

import pytest

from generation.claim_validation import validate_selected_evidence_catalog
from generation.evidence_mapping import extract_candidate_evidence_items, parse_experience_entry_to_dict
from generation.evidence_nodes import node_evidence_validator
from generation.state import EvidenceItem
from ingestion.bootstrapping import is_wiki_initialized
from schemas.cv_models import CVRoleEntry, StructuredCVDocument
from utils import validate_path

REPO_ROOT = validate_path(Path(__file__).resolve().parents[2])
EVAL_ROOT = validate_path(REPO_ROOT / "evals" / "fixtures" / "fictional_llm_wiki")
DATASET_PATH = validate_path(REPO_ROOT / "evals" / "datasets" / "fictional_profile_cases.json")


def _experience_files() -> list[Path]:
    """Return canonical experience pages from the fixed synthetic wiki."""
    experience_dir = validate_path(EVAL_ROOT / "wiki" / "experiences")
    return sorted(experience_dir.glob("*.md"))


def _load_experience_evidence() -> list[EvidenceItem]:
    """Parse synthetic wiki records into the same atomic evidence objects used by generation."""
    result = []
    for path in _experience_files():
        page = validate_path(path).read_text(encoding="utf-8")
        wrapped = f"--- CAREER ENTRY: {path.name} ---\n{page}\n--- END CAREER ENTRY ---"
        normalized = parse_experience_entry_to_dict(wrapped)
        result.extend(extract_candidate_evidence_items(experiences_raw=[normalized]))
    return result


def test_fictional_snapshot_has_a_complete_current_wiki_schema() -> None:
    """The synthetic directory is recognized as an initialized wiki using the canonical schema."""
    schema_path = validate_path(EVAL_ROOT / "schema.md")
    canonical_schema = validate_path(REPO_ROOT / "llm-wiki.template" / "schema.md")
    assert is_wiki_initialized(EVAL_ROOT)
    assert schema_path.read_text(encoding="utf-8") == canonical_schema.read_text(encoding="utf-8")


def test_fictional_wiki_experience_claims_retain_existing_raw_sources() -> None:
    """Experience parsing keeps each record's source file and stable wiki achievement reference."""
    evidence = _load_experience_evidence()
    assert len(evidence) == 7
    assert all(item.source_files == ["raw/rowan-career-history.md"] for item in evidence)
    assert {item.source_ref.split("#", maxsplit=1)[0] for item in evidence} == {
        "wiki/experiences/aster-loomworks-platform-reliability-engineer",
        "wiki/experiences/copper-fern-systems-software-engineer",
    }
    assert all(validate_path(EVAL_ROOT / item.source_files[0]).is_file() for item in evidence)


def test_fictional_eval_dataset_expected_facts_match_wiki_evidence() -> None:
    """The clean benchmark labels point to exact source-backed facts in the synthetic wiki."""
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    evidence = {item.source_ref: item.text for item in _load_experience_evidence()}
    baseline = next(case for case in dataset["cases"] if case["id"] == "platform-reliability-clean")
    for expected in baseline["expected_evidence"]:
        assert evidence[expected["source_ref"]] == expected["claim"]
    all_claim_text = " ".join(evidence.values()).casefold()
    assert all(prohibited.casefold() not in all_claim_text for prohibited in baseline["prohibited_claims"])


def test_fictional_supported_bullets_pass_current_provenance_gate() -> None:
    """The currently implemented export gate accepts fixture bullets tied to selected evidence IDs."""
    evidence = _load_experience_evidence()
    selected = [item.model_dump() for item in evidence]
    allowed_ids = validate_selected_evidence_catalog(selected)
    role_claims = evidence[:2]
    cv = StructuredCVDocument(
        experience_roles=[
            CVRoleEntry(
                title="Platform Reliability Engineer",
                organization="Aster Loomworks",
                bullets=[item.text for item in role_claims],
                bullet_evidence_ids=[[item.id] for item in role_claims],
            )
        ]
    )
    result = node_evidence_validator(
        {
            "selection_manifest": {"selected_evidence": selected},
            "structured_cv": cv.model_dump(),
        }
    )
    assert result["evidence_validation"]["status"] == "role_bullet_provenance_passed"
    assert result["evidence_validation"]["selected_evidence_count"] == len(allowed_ids)


def test_fictional_unsupported_claim_with_unknown_evidence_id_is_rejected() -> None:
    """The gate rejects a bullet referencing evidence that was not selected from the wiki."""
    evidence = _load_experience_evidence()
    selected = [item.model_dump() for item in evidence]
    cv = StructuredCVDocument(
        experience_roles=[
            CVRoleEntry(
                title="Platform Reliability Engineer",
                bullets=["Earned the Certified Kubernetes Administrator credential."],
                bullet_evidence_ids=[["ev_not_in_wiki"]],
            )
        ]
    )
    with pytest.raises(ValueError, match="unavailable evidence IDs"):
        node_evidence_validator(
            {
                "selection_manifest": {"selected_evidence": selected},
                "structured_cv": cv.model_dump(),
            }
        )
