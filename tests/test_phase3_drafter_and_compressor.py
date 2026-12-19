"""Phase 3 red-first tests for typed drafter, sole-support protection, and overflow warnings."""

from typing import Any

import pytest

from generation.drafter import _build_drafter_prompt
import generation.nodes as nodes_module
from generation.nodes import node_compressor, node_refiner
from generation.selection_nodes import node_evidence_selector
from generation.state import (
    EvidenceItem,
    JobRequirement,
    RegionalStrategy,
    RequirementSupport,
    SelectionManifest,
    TailoredLongDraft,
)
from schemas.cv_models import CompressionDecision, CVRoleEntry, StructuredCVDocument


def test_evidence_selector_marks_sole_support_and_selected_non_role_entities() -> None:
    """Selector must flag sole essential-requirement evidence and populate typed non-role entities."""
    reqs = [
        JobRequirement(id="req_k8s", text="Kubernetes orchestration", priority="essential", weight=1.5),
        JobRequirement(id="req_py", text="Python automation", priority="important", weight=1.0),
    ]
    candidates = [
        EvidenceItem(
            id="ev_k8s",
            source_ref="wiki/experiences/role-old#achievement-1",
            source_files=["raw/cv.pdf"],
            source_type="experience",
            role_or_project="Platform Engineer",
            text="Operated production Kubernetes clusters across 3 regions.",
            existing_role_score=0.6,
            estimated_words=8,
            supports=[RequirementSupport(requirement_id="req_k8s", relevance_score=0.9, support_strength="primary")],
        ),
        EvidenceItem(
            id="ev_py1",
            source_ref="wiki/experiences/role-new#achievement-1",
            source_files=["raw/cv.pdf"],
            source_type="experience",
            role_or_project="Staff Engineer",
            text="Built Python CLI tooling for deployments.",
            existing_role_score=0.9,
            estimated_words=7,
            supports=[RequirementSupport(requirement_id="req_py", relevance_score=0.85, support_strength="primary")],
        ),
        EvidenceItem(
            id="ev_py2",
            source_ref="wiki/experiences/role-new#achievement-2",
            source_files=["raw/cv.pdf"],
            source_type="experience",
            role_or_project="Staff Engineer",
            text="Automated Python release checks in CI.",
            existing_role_score=0.9,
            estimated_words=7,
            supports=[RequirementSupport(requirement_id="req_py", relevance_score=0.8, support_strength="secondary")],
        ),
        EvidenceItem(
            id="ev_proj",
            source_ref="wiki/projects/k8s-helper#description",
            source_files=["raw/cv.pdf"],
            source_type="project",
            role_or_project="K8s Helper",
            text="Open-source Kubernetes manifest validator written in Python.",
            existing_role_score=0.7,
            estimated_words=8,
            supports=[
                RequirementSupport(requirement_id="req_k8s", relevance_score=0.6, support_strength="supporting"),
                RequirementSupport(requirement_id="req_py", relevance_score=0.6, support_strength="supporting"),
            ],
        ),
    ]
    entries = [
        "--- CAREER ENTRY: role-old.md ---\n---\ntitle: Platform Engineer\norganization: OldCo\n---\n- Operated production Kubernetes clusters across 3 regions.\n",
        "--- CAREER ENTRY: role-new.md ---\n---\ntitle: Staff Engineer\norganization: NewCo\n---\n- Built Python CLI tooling.\n",
    ]
    # Note: ev_k8s is the ONLY experience item supporting req_k8s; ev_proj also supports req_k8s,
    # so let's test when only ev_k8s supports req_k8s:
    candidates[3].supports = [
        RequirementSupport(requirement_id="req_py", relevance_score=0.8, support_strength="secondary")
    ]

    result = node_evidence_selector({
        "requirements": [r.model_dump() for r in reqs],
        "candidate_evidence": [c.model_dump() for c in candidates],
        "selected_entries": entries,
        "strategy_metadata": RegionalStrategy(max_pages=2),
    })

    manifest = result["selection_manifest"]
    long_draft = result["long_draft"]
    assert manifest["sole_support_evidence_ids"] == ["ev_k8s"]
    selected_by_id = {item["id"]: item for item in manifest["selected_evidence"]}
    assert selected_by_id["ev_k8s"]["is_sole_requirement_support"] is True
    assert selected_by_id["ev_py1"]["is_sole_requirement_support"] is False
    assert len(long_draft["selected_non_role_entities"]) == 1
    assert long_draft["selected_non_role_entities"][0]["id"] == "ev_proj"


def test_drafter_prompt_uses_typed_long_draft_and_excludes_unselected_raw_dumps() -> None:
    """Drafter must consume typed long_draft & selected non-role entities, not unselected raw asset dumps."""
    selected_proj = EvidenceItem(
        id="ev_proj_sel",
        source_ref="wiki/projects/selected-proj#description",
        source_type="project",
        role_or_project="Selected OSS",
        text="SELECTED_OSS_PROJECT_FACT",
    )
    long_draft = TailoredLongDraft(
        hiring_thesis="Staff Engineer",
        selected_non_role_entities=[selected_proj.model_dump()],
    )
    state: Any = {
        "job_description": "Need Staff Engineer.",
        "long_draft": long_draft.model_dump(),
        "projects_entries": ["UNSELECTED_RAW_PROJECT_TEXT"],
        "patents_entries": ["UNSELECTED_RAW_PATENT_TEXT"],
        "notes_entries": ["UNSELECTED_RAW_NOTE_TEXT"],
        "case_studies_entries": ["UNSELECTED_RAW_CASE_STUDY_TEXT"],
        "education_entries": ["MSc Computer Science"],
        "skills_entries": ["Python, PostgreSQL"],
    }
    selected_evidence = [
        {
            "id": "ev_exp_1",
            "source_ref": "wiki/experiences/acme#achievement-1",
            "source_files": ["raw/cv.pdf"],
            "source_type": "experience",
            "role_or_project": "Staff Engineer",
            "text": "Reduced latency by 40%.",
        }
    ]

    prompt = _build_drafter_prompt(state, [], selected_evidence)

    assert "SELECTED_OSS_PROJECT_FACT" in prompt
    assert "UNSELECTED_RAW_PROJECT_TEXT" not in prompt
    assert "UNSELECTED_RAW_PATENT_TEXT" not in prompt
    assert "UNSELECTED_RAW_NOTE_TEXT" not in prompt
    assert "UNSELECTED_RAW_CASE_STUDY_TEXT" not in prompt


def test_compressor_prompt_includes_sole_support_protection(monkeypatch: pytest.MonkeyPatch) -> None:
    """node_compressor must pass sole_support_evidence_ids protection guidance to the LLM."""
    captured_prompts: list[str] = []
    before_doc = StructuredCVDocument(
        experience_roles=[
            CVRoleEntry(
                title="Staff Engineer",
                organization="NewCo",
                bullets=["Built Python CLI."],
                bullet_evidence_ids=[["ev_py1"]],
            ),
            CVRoleEntry(
                title="Platform Engineer",
                organization="OldCo",
                bullets=["Operated Kubernetes clusters."],
                bullet_evidence_ids=[["ev_k8s"]],
            ),
        ]
    )

    class _FakeCompressorLLM:
        def with_structured_output(self, schema: type[Any], **kwargs: Any) -> Any:
            _ = schema, kwargs
            return self

        def invoke(self, messages: list[Any]) -> StructuredCVDocument:
            captured_prompts.append(str(messages[-1].content))
            return StructuredCVDocument(
                experience_roles=before_doc.experience_roles,
                compression_manifest=[
                    CompressionDecision(
                        action="retained",
                        original_claims=["Built Python CLI."],
                        resulting_claim="Built Python CLI.",
                        evidence_ids=["ev_py1"],
                    ),
                    CompressionDecision(
                        action="retained",
                        original_claims=["Operated Kubernetes clusters."],
                        resulting_claim="Operated Kubernetes clusters.",
                        evidence_ids=["ev_k8s"],
                    ),
                ],
            )

    monkeypatch.setattr(nodes_module, "get_model_for_step", lambda *_, **__: _FakeCompressorLLM())

    manifest = SelectionManifest(
        sole_support_evidence_ids=["ev_k8s"],
        selected_evidence=[
            EvidenceItem(
                id="ev_py1",
                source_ref="wiki/experiences/new#achievement-1",
                source_type="experience",
                role_or_project="Staff Engineer",
                text="Built Python CLI.",
            ),
            EvidenceItem(
                id="ev_k8s",
                source_ref="wiki/experiences/old#achievement-1",
                source_type="experience",
                role_or_project="Platform Engineer",
                text="Operated Kubernetes clusters.",
                is_sole_requirement_support=True,
            ),
        ],
    )

    node_compressor({
        "structured_cv": before_doc.model_dump(),
        "draft_cv": "draft",
        "job_description": "Need Kubernetes & Python",
        "selection_manifest": manifest.model_dump(),
        "strategy_metadata": RegionalStrategy(max_pages=1),
        "compression_count": 0,
    })

    assert len(captured_prompts) == 1
    assert "ev_k8s" in captured_prompts[0]
    assert "PROTECTED" in captured_prompts[0].upper()


def test_refiner_surfaces_budget_overflow_warning_on_exhaustion() -> None:
    """node_refiner must set budget_overflow_warning when max compression passes are exhausted."""
    cmd_over = node_refiner({
        "draft_cv": "word " * 800,
        "compression_count": 2,
        "strategy_metadata": RegionalStrategy(max_pages=1),
    })
    assert cmd_over.goto == "evidence_validator"
    assert cmd_over.update is not None
    assert cmd_over.update["budget_overflow_warning"]

    cmd_ok = node_refiner({
        "draft_cv": "word " * 100,
        "compression_count": 1,
        "strategy_metadata": RegionalStrategy(max_pages=1),
    })
    assert cmd_ok.goto == "evidence_validator"
    assert cmd_ok.update is not None
    assert cmd_ok.update["budget_overflow_warning"] == ""
