"""Fail-fast contracts for model and state boundaries."""

from typing import Any
from unittest.mock import MagicMock
from pathlib import Path

import pytest
from pydantic import BaseModel

from generation.formatting import _extract_compressed_summary, invoke_drafter_llm_with_fallback, invoke_structured_llm
from generation.selection_nodes import _build_tailored_long_draft, node_evidence_selector
from generation.retrieval import (
    generate_skill_bridging_map,
    retrieve_and_score_projects,
    retrieve_and_score_published_works,
    retrieve_and_score_notes,
    retrieve_and_score_case_studies,
    retrieve_few_shots,
    get_subject_info,
    _parse_yaml_frontmatter_from_text,
    retrieve_and_deduplicate_education,
    retrieve_languages,
    retrieve_voice_guide,
    retrieve_company_entity,
    _read_linked_markdown_bodies,
)
from generation.pruning import _score_single_experience, calculate_experience_weight
from generation.grouping import _extract_end_date_normalized, _extract_start_date_normalized
from generation.state import EvidenceItem
from generation.state import JobRequirement
from generation.evidence_mapping import compute_requirement_supports
import generation.graph as graph_module
import generation.drafter as drafter_module
import generation.strategy as strategy_module
import kb_config
from langchain_core.messages import AIMessage
from schemas.cv_models import SkillBridgingOutput
from schemas.cv_models import CVRoleEntry, StructuredCVDocument
from schemas.config_models import StepModelConfig
from pydantic import ValidationError
from generation.evidence_nodes import node_evidence_validator


class ResponseSchema(BaseModel):
    value: str


def test_invalid_structured_compression_summary_is_rejected() -> None:
    with pytest.raises(ValueError):
        _extract_compressed_summary('{"summary": 42}')


def test_invalid_yaml_frontmatter_is_not_treated_as_missing() -> None:
    with pytest.raises(ValueError, match="frontmatter"):
        _parse_yaml_frontmatter_from_text("---\ntitle: [unterminated\n---\nbody")


def test_invalid_strategy_frontmatter_is_not_treated_as_empty() -> None:
    with pytest.raises(ValueError, match="frontmatter"):
        strategy_module._parse_yaml_frontmatter("---\ntitle: [unterminated\n---\nbody")


def test_invalid_strategy_file_is_not_discarded(tmp_path: Path) -> None:
    folder = tmp_path / "wiki" / "strategies" / "tracks"
    folder.mkdir(parents=True)
    (folder / "track.md").write_text("---\ntitle: [unterminated\n---\nbody", encoding="utf-8")
    with pytest.raises(ValueError, match="frontmatter"):
        strategy_module._load_strategy_frontmatters(tmp_path, "tracks")


def test_structured_failure_does_not_invoke_unstructured_model() -> None:
    model = MagicMock()
    model.with_structured_output.return_value.invoke.side_effect = ValueError("bad output")
    with pytest.raises(RuntimeError, match="Structured LLM invocation failed") as exc:
        invoke_structured_llm(model, ResponseSchema, [])
    assert isinstance(exc.value.__cause__, ValueError)
    model.invoke.assert_not_called()


def test_drafter_failure_does_not_retry() -> None:
    model = MagicMock()
    model.invoke.side_effect = RuntimeError("rate limit")
    with pytest.raises(RuntimeError, match="Drafting model invocation failed") as exc:
        invoke_drafter_llm_with_fallback(model, "system", "prompt")
    assert str(exc.value.__cause__) == "rate limit"
    assert model.invoke.call_count == 1


def test_selector_rejects_missing_inputs() -> None:
    state: Any = {}
    with pytest.raises(ValueError, match="requires requirements and candidate evidence"):
        node_evidence_selector(state)


def test_skill_bridging_preserves_valid_empty_mapping() -> None:
    model = MagicMock()
    model.with_structured_output.return_value.invoke.return_value = SkillBridgingOutput(mappings={})
    assert generate_skill_bridging_map(model, ["Python"], ["Python"]) == {}


def test_skill_bridging_surfaces_model_failure() -> None:
    model = MagicMock()
    model.with_structured_output.return_value.invoke.side_effect = ValueError("bad structured response")
    with pytest.raises(RuntimeError, match="Structured LLM invocation failed") as exc:
        generate_skill_bridging_map(model, ["Python"], ["Python"])
    assert isinstance(exc.value.__cause__, ValueError)
    model.invoke.assert_not_called()


def test_graph_does_not_retry_failed_node(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def failing_analyzer(state: Any) -> dict[str, Any]:
        calls.append(1)
        raise ConnectionError("provider unavailable")

    monkeypatch.setattr(graph_module, "node_job_analyzer", failing_analyzer)
    monkeypatch.setattr(graph_module, "get_coverage_selection_enabled", lambda: True)
    graph = graph_module.build_graph()
    with pytest.raises(ConnectionError, match="provider unavailable"):
        graph.invoke({"job_description": "example"})
    assert len(calls) == 1


def test_drafter_rejects_invalid_output_without_correction_call(monkeypatch: pytest.MonkeyPatch) -> None:
    model = MagicMock()
    model.invoke.return_value = AIMessage(content="not structured JSON")
    monkeypatch.setattr(drafter_module, "get_model_for_step", lambda _: model)
    monkeypatch.setattr(drafter_module, "_build_drafter_prompt", lambda *_: "prompt")
    monkeypatch.setattr(drafter_module, "load_prompt", lambda _: "system")
    with pytest.raises(ValueError):
        drafter_module.node_drafter({})
    assert model.invoke.call_count == 1


def test_openai_provider_is_configured_without_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    constructor = MagicMock()
    monkeypatch.setattr(kb_config, "ChatOpenAI", constructor)
    kb_config._build_openai_model("configured-model", 0, None)
    assert constructor.call_args.kwargs["max_retries"] == 0


def test_gemini_provider_is_configured_without_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    constructor = MagicMock()
    monkeypatch.setattr(kb_config.langchain_google_genai, "ChatGoogleGenerativeAI", constructor)
    kb_config._build_gemini_model("configured-model", 0)
    assert constructor.call_args.kwargs["max_retries"] == 0


def test_gemini_factory_preserves_the_configured_model_id(monkeypatch: pytest.MonkeyPatch) -> None:
    constructor = MagicMock()
    monkeypatch.setattr(kb_config.langchain_google_genai, "ChatGoogleGenerativeAI", constructor)
    kb_config._build_gemini_model("gemini-1.5-flash", 0)
    assert constructor.call_args.kwargs["model"] == "gemini-1.5-flash"


def test_secondary_model_configuration_is_rejected() -> None:
    with pytest.raises(ValidationError, match="fallback"):
        StepModelConfig.model_validate({
            "TYPE": "openai",
            "MODEL_NAME": "primary",
            "FALLBACK": {"TYPE": "openai", "MODEL_NAME": "secondary"},
        })


def test_missing_explicit_configuration_does_not_use_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = tmp_path / "missing.yaml"
    monkeypatch.setenv("CONFIG_FILE", str(missing))
    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        kb_config._resolve_config_file()


def test_experience_scoring_surfaces_provider_failure(tmp_path: Path) -> None:
    source = tmp_path / "role.md"
    source.write_text("Valid experience evidence. " * 4, encoding="utf-8")
    model = MagicMock()
    model.with_structured_output.return_value.invoke.side_effect = ConnectionError("provider unavailable")
    with pytest.raises(RuntimeError, match="Structured LLM invocation failed") as exc:
        _score_single_experience(model, source, ["Python"], "persona", "job", "{EXPERIENCE_CONTENT}")
    assert str(exc.value.__cause__) == "provider unavailable"


@pytest.mark.parametrize("field", ["start", "end"])
def test_invalid_experience_date_is_not_treated_as_today(field: str) -> None:
    dates = {"start": "2020-01-01", "end": "2022-01-01"}
    dates[field] = "2020-99-99"
    with pytest.raises(ValueError):
        calculate_experience_weight(90, {"dates": dates})


@pytest.mark.parametrize("field,normalizer", [
    ("start", _extract_start_date_normalized),
    ("end", _extract_end_date_normalized),
])
def test_malformed_explicit_experience_date_is_not_replaced(field: str, normalizer: Any) -> None:
    with pytest.raises(ValueError, match="date"):
        normalizer({"dates": {field: "not-a-date"}})


def test_project_retrieval_does_not_hide_unreadable_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    directory = tmp_path / "wiki" / "projects"
    directory.mkdir(parents=True)
    (directory / "project.md").write_text("content", encoding="utf-8")
    monkeypatch.setattr(Path, "read_text", MagicMock(side_effect=PermissionError("unreadable")))
    with pytest.raises(PermissionError, match="unreadable"):
        retrieve_and_score_projects(tmp_path, ["Python"], [])


@pytest.mark.parametrize(
    ("folder", "retrieve"),
    [
        ("patents", retrieve_and_score_published_works),
        ("notes", retrieve_and_score_notes),
        ("case-studies", retrieve_and_score_case_studies),
    ],
)
def test_asset_retrieval_does_not_hide_unreadable_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, folder: str, retrieve: Any
) -> None:
    directory = tmp_path / "wiki" / folder
    directory.mkdir(parents=True)
    (directory / "item.md").write_text("content", encoding="utf-8")
    monkeypatch.setattr(Path, "read_text", MagicMock(side_effect=PermissionError("unreadable")))
    with pytest.raises(PermissionError, match="unreadable"):
        retrieve(tmp_path, ["Python"], [])


def test_few_shot_retrieval_does_not_hide_unreadable_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    directory = tmp_path / "applications"
    directory.mkdir()
    (directory / "cv.md").write_text("content", encoding="utf-8")
    monkeypatch.setattr(Path, "read_text", MagicMock(side_effect=PermissionError("unreadable")))
    with pytest.raises(PermissionError, match="unreadable"):
        retrieve_few_shots(tmp_path, ["Python"])


def test_unreadable_profile_is_not_treated_as_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    directory = tmp_path / "wiki"
    directory.mkdir()
    (directory / "profile.md").write_text("content", encoding="utf-8")
    monkeypatch.setattr(Path, "read_text", MagicMock(side_effect=PermissionError("unreadable")))
    with pytest.raises(PermissionError, match="unreadable"):
        get_subject_info(tmp_path)


@pytest.mark.parametrize("kind", ["education", "language", "voice", "company"])
def test_unreadable_optional_source_is_not_silently_discarded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str
) -> None:
    locations = {
        "education": "wiki/education/course.md",
        "language": "wiki/languages/language.md",
        "voice": "wiki/voice/my-voice.md",
        "company": "wiki/entities/company.md",
    }
    source = tmp_path / locations[kind]
    source.parent.mkdir(parents=True)
    source.write_text("content", encoding="utf-8")
    monkeypatch.setattr(Path, "read_text", MagicMock(side_effect=PermissionError("unreadable")))
    with pytest.raises(PermissionError, match="unreadable"):
        if kind == "education":
            retrieve_and_deduplicate_education(tmp_path)
        elif kind == "language":
            retrieve_languages(tmp_path)
        elif kind == "voice":
            retrieve_voice_guide(tmp_path)
        else:
            retrieve_company_entity(tmp_path, "company")


def test_unreadable_person_entity_is_not_silently_discarded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    directory = tmp_path / "wiki" / "entities"
    directory.mkdir(parents=True)
    (directory / "person.md").write_text("content", encoding="utf-8")
    monkeypatch.setattr(Path, "read_text", MagicMock(side_effect=PermissionError("unreadable")))
    with pytest.raises(PermissionError, match="unreadable"):
        get_subject_info(tmp_path)


def test_unreadable_linked_source_is_not_silently_discarded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "linked.md").write_text("content", encoding="utf-8")
    monkeypatch.setattr(Path, "read_text", MagicMock(side_effect=PermissionError("unreadable")))
    with pytest.raises(PermissionError, match="unreadable"):
        _read_linked_markdown_bodies(tmp_path, ["linked"])


@pytest.mark.parametrize("kind", ["location", "track"])
def test_unreadable_selected_strategy_stops_generation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str
) -> None:
    source = tmp_path / "strategy.md"
    source.write_text("strategy", encoding="utf-8")
    finder = "_find_location_strategy_file" if kind == "location" else "_find_track_strategy_file"
    monkeypatch.setattr(strategy_module, finder, lambda *_: source)
    monkeypatch.setattr(Path, "read_text", MagicMock(side_effect=PermissionError("unreadable")))
    with pytest.raises(PermissionError, match="unreadable"):
        if kind == "location":
            strategy_module.resolve_regional_strategy(tmp_path, "region")
        else:
            strategy_module.resolve_track_strategy(tmp_path, "track")


def test_strategy_discovery_propagates_filesystem_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "exists", MagicMock(side_effect=PermissionError("unreadable")))
    with pytest.raises(PermissionError, match="unreadable"):
        strategy_module.discover_available_strategies(tmp_path)


@pytest.mark.parametrize("finder", [
    strategy_module._find_location_strategy_file,
    strategy_module._find_track_strategy_file,
])
def test_strategy_lookup_propagates_filesystem_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, finder: Any
) -> None:
    monkeypatch.setattr(Path, "exists", MagicMock(side_effect=PermissionError("unreadable")))
    with pytest.raises(PermissionError, match="unreadable"):
        finder(tmp_path, "region")


def test_final_gate_rejects_role_metadata_changed_after_drafting() -> None:
    cv = StructuredCVDocument(experience_roles=[CVRoleEntry(
        title="Engineer", organization="Invented", bullets=["Improved reliability"],
        bullet_evidence_ids=[["ev_1"]],
    )])
    state: Any = {
        "structured_cv": cv.model_dump(),
        "selected_entries": [
            "--- CAREER ENTRY: role-a.md | START_DATE: 2020-01-01 ---\n"
            "---\ntitle: Engineer\norganization: Real Employer\n"
            "dates:\n  start: '2020-01-01'\n  end: Present\n---\n- Improved reliability\n"
            "--- END CAREER ENTRY ---\n"
        ],
        "selection_manifest": {"selected_evidence": [{
            "id": "ev_1", "source_ref": "wiki/experiences/role-a#achievement-1",
            "source_files": ["raw/history.md"],
        }]},
    }
    with pytest.raises(ValueError, match="role metadata"):
        node_evidence_validator(state)


def test_final_gate_distinguishes_roles_with_the_same_title() -> None:
    roles = [
        CVRoleEntry(title="Engineer", organization=employer, bullets=[claim], bullet_evidence_ids=[[evidence_id]])
        for employer, claim, evidence_id in [("First", "First result", "ev_a"), ("Second", "Second result", "ev_b")]
    ]
    entries = [
        f"--- CAREER ENTRY: {slug}.md ---\n---\ntitle: Engineer\norganization: {employer}\n---\n- {claim}\n"
        for slug, employer, claim in [("role-a", "First", "First result"), ("role-b", "Second", "Second result")]
    ]
    selected = [
        {"id": evidence_id, "source_ref": f"wiki/experiences/{slug}#achievement-1", "source_files": ["raw.md"]}
        for evidence_id, slug in [("ev_a", "role-a"), ("ev_b", "role-b")]
    ]
    result = node_evidence_validator({
        "structured_cv": StructuredCVDocument(experience_roles=roles).model_dump(),
        "selected_entries": entries,
        "selection_manifest": {"selected_evidence": selected},
    })
    assert [role["organization"] for role in result["structured_cv"]["experience_roles"]] == ["First", "Second"]


def test_long_draft_keeps_same_title_roles_separate() -> None:
    entries = [
        f"--- CAREER ENTRY: {slug}.md ---\n---\ntitle: Engineer\norganization: {employer}\n---\n- {claim}\n"
        for slug, employer, claim in [("role-a", "First", "First result"), ("role-b", "Second", "Second result")]
    ]
    evidence = [
        EvidenceItem(id=evidence_id, source_ref=f"wiki/experiences/{slug}#achievement-1",
                     source_type="experience", role_or_project="Engineer", text=claim)
        for evidence_id, slug, claim in [("ev_a", "role-a", "First result"), ("ev_b", "role-b", "Second result")]
    ]
    draft = _build_tailored_long_draft({"selected_entries": entries}, evidence)
    assert [role["organization"] for role in draft["synthesized_roles"]] == ["First", "Second"]
    assert [[bullet["evidence_ids"] for bullet in role["bullets"]] for role in draft["synthesized_roles"]] == [
        [["ev_a"]], [["ev_b"]]
    ]


@pytest.mark.parametrize("text", [
    "Automated weekly PostgreSQL capacity reports with Python, reducing preparation time from 4 hours to 35 minutes.",
    "Reworked three PostgreSQL queries, reducing p95 response time from 820 milliseconds to 510 milliseconds.",
])
def test_direct_database_evidence_is_not_discarded_by_keyword_dilution(text: str) -> None:
    requirement = JobRequirement(
        id="db", text="Proficient in PostgreSQL operations and database management",
        keywords=["PostgreSQL", "database operations", "DBA", "database management"],
    )
    evidence = EvidenceItem(id="ev", source_ref="wiki/experiences/role#achievement-1",
                            source_type="experience", role_or_project="Engineer", text=text)
    compute_requirement_supports([requirement], [evidence])
    assert [support.requirement_id for support in evidence.supports] == ["db"]


def test_negated_keyword_is_not_treated_as_positive_evidence() -> None:
    requirement = JobRequirement(id="db", text="PostgreSQL operations", keywords=["PostgreSQL"])
    evidence = EvidenceItem(id="ev", source_ref="wiki/experiences/role#achievement-1",
                            source_type="experience", role_or_project="Engineer",
                            text="No PostgreSQL experience or database responsibilities.")
    compute_requirement_supports([requirement], [evidence])
    assert not evidence.supports


def test_unrelated_evidence_does_not_match_database_keyword() -> None:
    requirement = JobRequirement(id="db", text="PostgreSQL operations", keywords=["PostgreSQL"])
    evidence = EvidenceItem(id="ev", source_ref="wiki/experiences/role#achievement-1",
                            source_type="experience", role_or_project="Engineer",
                            text="Organized a company charity event.")
    compute_requirement_supports([requirement], [evidence])
    assert not evidence.supports


def test_keyword_matching_rejects_substrings() -> None:
    requirement = JobRequirement(id="db", text="PostgreSQL operations", keywords=["PostgreSQL"])
    evidence = EvidenceItem(id="ev", source_ref="wiki/experiences/role#achievement-1",
                            source_type="experience", role_or_project="Engineer",
                            text="Worked on PostgreSQLish mock data for a presentation.")
    compute_requirement_supports([requirement], [evidence])
    assert not evidence.supports


def test_openai_reasoning_model_omits_temperature_unless_reasoning_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """GPT-6/reasoning models must omit temperature unless reasoning_effort is explicitly 'none'."""
    constructor = MagicMock()
    monkeypatch.setattr(kb_config, "ChatOpenAI", constructor)

    kb_config._build_openai_model("gpt-6.1-terra", 0, None)
    assert "temperature" not in constructor.call_args.kwargs

    kb_config._build_openai_model("gpt-6-luna", 0, None, reasoning_effort="low")
    assert constructor.call_args.kwargs["reasoning_effort"] == "low"
    assert "temperature" not in constructor.call_args.kwargs

    kb_config._build_openai_model("gpt-6.1-terra", 0, None, reasoning_effort="none")
    assert constructor.call_args.kwargs["reasoning_effort"] == "none"
    assert constructor.call_args.kwargs["temperature"] == 0

    kb_config._build_openai_model("gpt-4.1", 0, None)
    assert constructor.call_args.kwargs["temperature"] == 0
    assert "reasoning_effort" not in constructor.call_args.kwargs


def test_step_model_config_validates_reasoning_effort() -> None:
    """StepModelConfig accepts valid REASONING_EFFORT values and rejects unknown ones."""
    cfg = StepModelConfig.model_validate({
        "TYPE": "openai",
        "MODEL_NAME": "gpt-6.1-terra",
        "REASONING_EFFORT": "low",
    })
    assert cfg.REASONING_EFFORT == "low"
    with pytest.raises(ValidationError):
        StepModelConfig.model_validate({
            "TYPE": "openai",
            "MODEL_NAME": "gpt-6.1-terra",
            "REASONING_EFFORT": "bogus",
        })
