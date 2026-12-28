"""Deterministic eval checks using the fictional CareerOS wiki snapshot."""

import json
from collections import Counter
from pathlib import Path

import pytest

from generation.claim_validation import (
    validate_compression_manifest,
    validate_cv_bullet_evidence,
    validate_selected_evidence_catalog,
)
from generation.evidence_mapping import (
    assign_redundancy_groups,
    compute_requirement_supports,
    extract_candidate_evidence_items,
    parse_experience_entry_to_dict,
)
from generation.evidence_nodes import node_evidence_validator
from generation.evidence_selection import optimize_evidence_selection
from generation.node_helpers import retrieve_typed_languages
from generation.retrieval import retrieve_and_score_published_works
from generation.state import EvidenceItem, JobRequirement, SelectionConfig
from ingestion.bootstrapping import is_wiki_initialized
from schemas.cv_models import CompressionDecision, CVRoleEntry, StructuredCVDocument
from utils import validate_path

REPO_ROOT = validate_path(Path(__file__).resolve().parents[2])
EVAL_ROOT = validate_path(REPO_ROOT / "evals" / "fixtures" / "fictional_llm_wiki")
DATASET_PATH = validate_path(REPO_ROOT / "evals" / "datasets" / "fictional_profile_cases.json")
RAW_CAREER_HISTORY = validate_path(EVAL_ROOT / "raw" / "rowan-career-history.md")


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


def _baseline_requirements() -> list[JobRequirement]:
    """Return fixed, offline requirements for the platform-reliability scenario."""
    return [
        JobRequirement(
            id="incident-response",
            text="Incident response and service recovery",
            keywords=["incident", "recovery", "on-call", "restore"],
        ),
        JobRequirement(
            id="postgresql-operations",
            text="PostgreSQL operations and performance",
            keywords=["PostgreSQL", "query", "capacity"],
        ),
        JobRequirement(
            id="database-query-performance",
            text="Database query performance",
            keywords=["queries", "response time", "p95", "milliseconds"],
        ),
        JobRequirement(
            id="deployment-health",
            text="Deployment health and release reliability",
            keywords=["deployment", "health", "release"],
        ),
        JobRequirement(
            id="python-automation",
            text="Python automation",
            keywords=["Python", "automated", "automation"],
        ),
    ]


def test_fictional_snapshot_has_a_complete_current_wiki_schema() -> None:
    """The synthetic directory is recognized as an initialized wiki using the canonical schema."""
    schema_path = validate_path(EVAL_ROOT / "schema.md")
    canonical_schema = validate_path(REPO_ROOT / "llm-wiki.template" / "schema.md")
    assert is_wiki_initialized(EVAL_ROOT)
    assert schema_path.read_text(encoding="utf-8") == canonical_schema.read_text(encoding="utf-8")


def test_fictional_wiki_experience_claims_retain_existing_raw_sources() -> None:
    """Experience parsing keeps each record's source file and stable wiki achievement reference."""
    evidence = _load_experience_evidence()
    assert len(evidence) == 8
    assert all(item.source_files == ["raw/rowan-career-history.md"] for item in evidence)
    assert {item.source_ref.split("#", maxsplit=1)[0] for item in evidence} == {
        "wiki/experiences/aster-loomworks-platform-reliability-engineer",
        "wiki/experiences/copper-fern-systems-software-engineer",
    }
    assert all(validate_path(EVAL_ROOT / item.source_files[0]).is_file() for item in evidence)


def test_fictional_ingestion_retains_all_source_achievements_without_additions() -> None:
    """Every source achievement appears exactly once in the canonical experience pages."""
    raw_text = RAW_CAREER_HISTORY.read_text(encoding="utf-8")
    source_achievements = Counter(
        line.removeprefix("- ") for line in raw_text.splitlines() if line.startswith("- ")
    )
    canonical_achievements = Counter(item.text for item in _load_experience_evidence())

    assert source_achievements == canonical_achievements


def test_fictional_eval_dataset_expected_facts_match_wiki_evidence() -> None:
    """The clean benchmark labels point to exact source-backed facts in the synthetic wiki."""
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    evidence = {item.source_ref: item.text for item in _load_experience_evidence()}
    baseline = next(case for case in dataset["cases"] if case["id"] == "platform-reliability-clean")
    for expected in baseline["expected_evidence"]:
        assert evidence[expected["source_ref"]] == expected["claim"]
    all_claim_text = " ".join(evidence.values()).casefold()
    assert all(prohibited.casefold() not in all_claim_text for prohibited in baseline["prohibited_claims"])


def test_fictional_retrieval_support_mapping_recalls_labeled_evidence() -> None:
    """The deterministic support mapper should find all manually labeled relevant fixture claims."""
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    baseline = next(case for case in dataset["cases"] if case["id"] == "platform-reliability-clean")
    requirements = _baseline_requirements()
    evidence = _load_experience_evidence()
    compute_requirement_supports(requirements, evidence)

    labels = {item["source_ref"]: item["relevance"] for item in baseline["evidence_relevance"]}
    relevant_refs = {
        source_ref for source_ref, relevance in labels.items() if relevance in {"direct", "supporting"}
    }
    supported_refs = {item.source_ref for item in evidence if item.supports}
    expected_refs = {item["source_ref"] for item in baseline["expected_evidence"]}
    irrelevant_refs = {ref for ref, relevance in labels.items() if relevance == "irrelevant"}

    assert set(labels) == {item.source_ref for item in evidence}
    assert relevant_refs <= supported_refs
    assert expected_refs <= supported_refs
    assert irrelevant_refs.isdisjoint(supported_refs)


def test_fictional_evidence_selection_excludes_labeled_distractor() -> None:
    """Offline selection should retain relevant claims and exclude unsupported distractor evidence."""
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    baseline = next(case for case in dataset["cases"] if case["id"] == "platform-reliability-clean")
    evidence = _load_experience_evidence()
    requirements = _baseline_requirements()
    compute_requirement_supports(requirements, evidence)
    assign_redundancy_groups(evidence)

    manifest = optimize_evidence_selection(
        requirements,
        evidence,
        SelectionConfig(content_budget_words=1200),
    )
    relevance = {item["source_ref"]: item["relevance"] for item in baseline["evidence_relevance"]}
    selected_refs = {item.source_ref for item in manifest.selected_evidence}
    excluded_refs = {item.source_ref for item in manifest.excluded_evidence}
    relevant_refs = {ref for ref, label in relevance.items() if label in {"direct", "supporting"}}
    distractor_refs = {ref for ref, label in relevance.items() if label == "irrelevant"}
    expected_refs = {item["source_ref"] for item in baseline["expected_evidence"]}

    assert distractor_refs.isdisjoint(selected_refs)
    assert distractor_refs <= excluded_refs
    assert selected_refs <= relevant_refs
    assert expected_refs <= selected_refs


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
                location="Example City, Example Region",
                dates_display="2022-04-01 - Present",
                bullets=[item.text for item in role_claims],
                bullet_evidence_ids=[[item.id] for item in role_claims],
            )
        ]
    )
    result = node_evidence_validator(
        {
            "selection_manifest": {"selected_evidence": selected},
            "structured_cv": cv.model_dump(),
            "selected_entries": [
                f"--- CAREER ENTRY: {path.name} ---\n{path.read_text(encoding='utf-8')}\n--- END CAREER ENTRY ---"
                for path in _experience_files()
            ],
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


def test_fictional_draft_compression_accounts_for_claims_and_evidence() -> None:
    """Retained, combined, and omitted fixture claims keep a complete evidence audit trail."""
    evidence = _load_experience_evidence()
    selected = [item.model_dump() for item in evidence]
    allowed_ids = validate_selected_evidence_catalog(selected)
    source_claims = evidence[:3]
    distractor = next(item for item in evidence if "charity book drive" in item.text)
    before = StructuredCVDocument(
        experience_roles=[
            CVRoleEntry(
                title="Platform Reliability Engineer",
                organization="Aster Loomworks",
                bullets=[item.text for item in source_claims] + [distractor.text],
                bullet_evidence_ids=[[item.id] for item in source_claims] + [[distractor.id]],
            )
        ]
    )
    combined_claim = f"{source_claims[0].text} {source_claims[1].text}"
    after = StructuredCVDocument(
        experience_roles=[
            CVRoleEntry(
                title="Platform Reliability Engineer",
                organization="Aster Loomworks",
                bullets=[combined_claim, source_claims[2].text],
                bullet_evidence_ids=[
                    [source_claims[0].id, source_claims[1].id],
                    [source_claims[2].id],
                ],
            )
        ],
        compression_manifest=[
            CompressionDecision(
                action="combined",
                original_claims=[source_claims[0].text, source_claims[1].text],
                resulting_claim=combined_claim,
                evidence_ids=[source_claims[0].id, source_claims[1].id],
            ),
            CompressionDecision(
                action="retained",
                original_claims=[source_claims[2].text],
                resulting_claim=source_claims[2].text,
                evidence_ids=[source_claims[2].id],
            ),
            CompressionDecision(
                action="omitted",
                original_claims=[distractor.text],
                evidence_ids=[distractor.id],
                reason="Unrelated to the target role.",
            ),
        ],
    )

    validate_compression_manifest(before, after)
    validate_cv_bullet_evidence(after, allowed_ids)


def test_fictional_compression_rejects_dropped_source_reference() -> None:
    """A draft cannot combine fixture claims while dropping one contributing evidence ID."""
    evidence = _load_experience_evidence()[:2]
    combined_claim = f"{evidence[0].text} {evidence[1].text}"
    before = StructuredCVDocument(
        experience_roles=[
            CVRoleEntry(
                title="Platform Reliability Engineer",
                bullets=[item.text for item in evidence],
                bullet_evidence_ids=[[item.id] for item in evidence],
            )
        ]
    )
    after = StructuredCVDocument(
        experience_roles=[
            CVRoleEntry(
                title="Platform Reliability Engineer",
                bullets=[combined_claim],
                bullet_evidence_ids=[[evidence[0].id]],
            )
        ],
        compression_manifest=[
            CompressionDecision(
                action="combined",
                original_claims=[item.text for item in evidence],
                resulting_claim=combined_claim,
                evidence_ids=[item.id for item in evidence],
            )
        ],
    )

    with pytest.raises(ValueError, match="resulting claim"):
        validate_compression_manifest(before, after)


def test_fictional_published_works_and_languages_retrieval() -> None:
    """Fictional wiki fixtures exercise published-works retrieval and typed language loading."""
    works = retrieve_and_score_published_works(
        EVAL_ROOT,
        ["PostgreSQL", "Python"],
        ["aster-loomworks-platform-reliability-engineer"],
    )
    assert any("PUBLICATION ENTRY: pub-postgresql-failover-runbooks.md" in entry for entry in works)
    languages = retrieve_typed_languages(EVAL_ROOT)
    assert any(lang.language == "English" and lang.cefr == "C1" for lang in languages)
