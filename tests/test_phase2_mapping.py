"""Phase 2 red-first tests for lossless retrieval and parallel per-role semantic mapping."""

from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
import pytest

import generation.nodes as nodes_module
from generation.evidence_mapping import extract_candidate_evidence_items, map_roles_to_requirements
from generation.state import EvidenceItem, JobRequirement
from schemas.cv_models import SkillBridgingOutput


class _StepModel(BaseChatModel):
    """Minimal structured model double for Phase 2 tests."""

    responder: Any
    calls: list[str] = []

    def with_structured_output(self, schema: type[Any], **kwargs: Any) -> Any:
        _ = kwargs

        def _run(messages: list[BaseMessage]) -> Any:
            self.calls.append(schema.__name__)
            raw = self.responder(messages, schema)
            return schema.model_validate_json(raw)

        return RunnableLambda(_run)

    @property
    def _llm_type(self) -> str:
        return "phase2-step-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        _ = messages, stop, run_manager, kwargs
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="{}"))])


def _setup_wiki_with_many_and_old_achievements(tmp_path: Path) -> Path:
    wiki = tmp_path / "wiki"
    for folder in [
        "experiences",
        "education",
        "skills",
        "projects",
        "patents",
        "notes",
        "case-studies",
        "languages",
        "voice",
        "strategies/locations",
        "strategies/tracks",
    ]:
        (wiki / folder).mkdir(parents=True, exist_ok=True)
    (wiki / "profile.md").write_text("---\nname: Candidate\n---\n", encoding="utf-8")
    (wiki / "strategies" / "locations" / "emea.md").write_text(
        "---\ntype: strategy-location\nregions: [emea]\nis_fallback: true\nmax_pages: 1\n---\n",
        encoding="utf-8",
    )
    (wiki / "strategies" / "tracks" / "staff-principal.md").write_text(
        "---\ntype: strategy-track\ncareer_stream: professional_ic\norg_culture: corporate\n---\n",
        encoding="utf-8",
    )
    bullets = "\n".join(
        f"- **Achievement {i}**: Delivered measurable platform outcome number {i} with Python."
        for i in range(1, 13)
    )
    (wiki / "experiences" / "2005-legacy-corp.md").write_text(
        "---\n"
        "type: experience\n"
        "title: Senior Engineer\n"
        "organization: '[[legacy-corp]]'\n"
        "location: London\n"
        "dates:\n"
        "  start: '2005-01-01'\n"
        "  end: '2008-06-01'\n"
        "employment_type: Permanent\n"
        "sources:\n"
        "  - raw/cv.pdf\n"
        "---\n\n"
        "## Key STAR Achievements\n\n"
        f"{bullets}\n",
        encoding="utf-8",
    )
    return tmp_path


def test_node_retriever_preserves_all_raw_achievements_without_llm_compression(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """node_retriever must pass all raw achievements from old and large roles without LLM scoring/compression."""
    wiki_dir = _setup_wiki_with_many_and_old_achievements(tmp_path)
    retrieval_model = _StepModel(
        responder=lambda *_: SkillBridgingOutput(mappings={}).model_dump_json(),
    )
    monkeypatch.setattr(nodes_module, "get_wiki_dir", lambda: wiki_dir)
    monkeypatch.setattr(nodes_module, "get_strategy_default", lambda: "emea")
    monkeypatch.setattr(nodes_module, "get_model_for_step", lambda *_, **__: retrieval_model)

    result = nodes_module.node_retriever({
        "job_description": "Need Python platform engineer.",
        "target_persona": "Staff Engineer",
        "primary_keywords": ["Python"],
        "target_region": "emea",
        "target_track": "staff-principal",
        "target_locations": ["London"],
        "cv_expectations": "Concise",
    })

    entries = result["selected_entries"]
    assert len(entries) == 1
    for i in range(1, 13):
        assert f"Delivered measurable platform outcome number {i} with Python." in entries[0]
    assert "ExperienceScoreOutput" not in retrieval_model.calls


def test_map_roles_to_requirements_batches_once_per_role_in_parallel() -> None:
    """Semantic mapper sends role metadata once per role and recovers synonym matches."""
    seen_prompts: list[str] = []

    def _responder(messages: list[BaseMessage], schema: type[Any]) -> str:
        prompt = str(messages[-1].content)
        seen_prompts.append(prompt)
        if "role-a" in prompt:
            return schema.model_validate({
                "role_relevance_score": 88,
                "bullet_mappings": [
                    {
                        "evidence_id": "ev_a1",
                        "supports": [
                            {
                                "requirement_id": "req_db",
                                "relevance_score": 0.85,
                                "support_strength": "primary",
                                "rationale": "Relational database tuning maps to PostgreSQL operations.",
                            }
                        ],
                    }
                ],
            }).model_dump_json()
        return schema.model_validate({
            "role_relevance_score": 40,
            "bullet_mappings": [],
        }).model_dump_json()

    model = _StepModel(responder=_responder)
    reqs = [JobRequirement(id="req_db", text="PostgreSQL operations", priority="essential", keywords=["PostgreSQL"])]
    candidates = [
        EvidenceItem(
            id="ev_a1",
            source_ref="wiki/experiences/role-a#achievement-1",
            source_type="experience",
            role_or_project="Staff Engineer",
            text="Tuned relational database query plans to cut p95 latency by 40%.",
        ),
        EvidenceItem(
            id="ev_a2",
            source_ref="wiki/experiences/role-a#achievement-2",
            source_type="experience",
            role_or_project="Staff Engineer",
            text="Organized team lunch.",
        ),
        EvidenceItem(
            id="ev_b1",
            source_ref="wiki/experiences/role-b#achievement-1",
            source_type="experience",
            role_or_project="Junior Engineer",
            text="Maintained internal wiki.",
        ),
    ]
    role_catalog = {
        "role-a": {"title": "Staff Engineer", "organization": "Acme", "dates_display": "2022 - Present"},
        "role-b": {"title": "Junior Engineer", "organization": "Beta", "dates_display": "2018 - 2020"},
    }

    map_roles_to_requirements(model, reqs, candidates, role_catalog)

    assert len(seen_prompts) == 2
    assert [s.requirement_id for s in candidates[0].supports] == ["req_db"]
    assert candidates[0].existing_role_score == pytest.approx(0.88)
    assert candidates[1].existing_role_score == pytest.approx(0.88)
    assert candidates[1].supports == []
    assert candidates[2].existing_role_score == pytest.approx(0.40)


def test_map_roles_to_requirements_fails_fast_on_llm_error() -> None:
    """Role semantic mapping must surface provider/schema failures rather than falling back."""
    def _failing(*_: Any) -> str:
        raise ConnectionError("provider down")

    model = _StepModel(responder=_failing)
    reqs = [JobRequirement(id="req_db", text="PostgreSQL", priority="essential")]
    candidates = [
        EvidenceItem(
            id="ev_a1",
            source_ref="wiki/experiences/role-a#achievement-1",
            source_type="experience",
            role_or_project="Staff Engineer",
            text="Managed PostgreSQL clusters.",
        )
    ]
    with pytest.raises(RuntimeError, match="Structured LLM invocation failed"):
        map_roles_to_requirements(model, reqs, candidates, {})


def test_extract_candidate_evidence_items_normalizes_all_asset_types() -> None:
    """extract_candidate_evidence_items must normalize experiences, projects, patents, case studies, and notes."""
    items = extract_candidate_evidence_items(
        experiences_raw=[
            {
                "title": "Staff Engineer",
                "score": 0.9,
                "source_ref": "2024-acme",
                "source_files": ["raw/cv.pdf"],
                "achievements": "Built distributed cache cutting latency by 40%.\nShort",
            }
        ],
        projects_raw=[
            {"title": "CacheMesh", "description": "Open-source distributed cache in Rust.", "sources": ["raw/gh.md"]},
            {"title": "Tiny", "description": "Too short"},
        ],
        patents_raw=[
            {"title": "US-123", "abstract": "Method for deterministic consensus across edge nodes.", "score": 0.85},
        ],
        case_studies_raw=[
            {"title": "Retail Migration", "summary": "Migrated 50 stores to Kubernetes with zero downtime."},
        ],
        notes_raw=[
            {"title": "Architecture Note", "text": "Evaluated Kafka vs RabbitMQ for event streaming."},
        ],
    )

    by_type = {item.source_type: item for item in items}
    assert set(by_type) == {"experience", "project", "patent", "case_study", "note"}
    assert by_type["experience"].source_ref == "wiki/experiences/2024-acme#achievement-1"
    assert by_type["experience"].source_files == ["raw/cv.pdf"]
    assert by_type["project"].role_or_project == "CacheMesh"
    assert by_type["patent"].impact_assessment == pytest.approx(0.8)
    assert by_type["case_study"].existing_role_score == pytest.approx(0.7)
    assert by_type["note"].source_ref == "note:Architecture Note#text"
