"""Exercise the compiled CV graph with deterministic model responses."""

import json
from pathlib import Path
import re
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
import pytest

import generation.analysis_nodes as analysis_nodes
import generation.drafter as drafter
import generation.nodes as nodes
import generation.selection_nodes as selection_nodes
import kb_config
from generation.graph import build_graph
from schemas.cv_models import CVRoleEntry, DraftNarrativeOutput, StructuredCVDocument


ROOT = Path(__file__).resolve().parents[2]


class FakeModel:
    """Return controlled outputs while retaining inputs for handoff assertions."""

    def __init__(self, step: str, seen: dict[str, list[str]]) -> None:
        self.step = step
        self.seen = seen

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        def respond(messages: list[Any]) -> Any:
            self.seen.setdefault(schema.__name__, []).append(str(messages[-1].content))
            if schema.__name__ in self.seen.get("fail_schemas", []):
                raise ConnectionError("fake provider unavailable")
            if schema.__name__ == "DraftNarrativeOutput":
                self.seen.setdefault("DRAFTING", []).append(str(messages[-1].content))
                match = re.search(
                    r"Evidence ID: ([^;]+); Source: (wiki/experiences/[^;]+);[^\]]+\] ([^\n]+)",
                    str(messages[-1].content),
                )
                if match is None:
                    raise AssertionError("Drafter did not receive selected experience evidence")
                evidence_id, _, claim = match.groups()
                return DraftNarrativeOutput(
                    professional_summary="Experience in [[incident response]].",
                    bullet_phrasings=[{"evidence_id": evidence_id, "text": claim}],
                )
            if schema.__name__ == "RoleEvidenceMappingOutput":
                ev_ids = sorted(set(re.findall(r"ev_[0-9a-f]+", str(messages[-1].content))))
                return schema.model_validate({
                    "role_relevance_score": 90,
                    "bullet_mappings": [
                        {
                            "evidence_id": ev_id,
                            "supports": [
                                {
                                    "requirement_id": "recovery",
                                    "relevance_score": 0.9,
                                    "support_strength": "primary",
                                    "rationale": "Incident response evidence.",
                                }
                            ],
                        }
                        for ev_id in ev_ids
                    ],
                })
            outputs: dict[str, dict[str, Any]] = {
                "ExperienceScoreOutput": {"score": 90, "justification": "Relevant experience"},
                "SkillBridgingOutput": {"mappings": {}},
                "RequirementMapperOutput": {"requirements": [{
                    "id": "recovery",
                    "text": "Service recovery and incident response",
                    "category": "core_technical",
                    "stated_requirement_level": "stated_unlabeled",
                    "source_section": None,
                    "employer_label_text": None,
                    "priority": "essential",
                    "weight": 1.8,
                    "match_logic": "all",
                    "alternatives": [],
                    "caveat": None,
                    "required_ownership": "hands-on reliability engineering",
                    "importance_rationale": "Primary responsibility stated in JD.",
                    "keywords": ["incident", "recovery"],
                    "source_text": "incident response and service recovery.",
                    "additional_source_texts": [],
                }], "eligibility_constraints": []},
            }
            return schema.model_validate(outputs[schema.__name__])
        return RunnableLambda(respond)

    def invoke(self, messages: list[Any]) -> AIMessage:
        prompt = str(messages[-1].content)
        self.seen.setdefault(self.step, []).append(prompt)
        if self.step == "ANALYSIS":
            return AIMessage(content=json.dumps({
                "stated": {
                    "posting_organization_type": "direct_employer",
                    "recruitment_agency_name": None,
                    "target_employer_name": "Example Corp",
                    "target_organization_slug": "example-corp",
                    "unnamed_employer_descriptor": None,
                    "target_role": "Reliability Engineer",
                    "locations": ["EMEA"],
                    "host_country": None,
                    "work_mode": "remote",
                    "employment_contract": "permanent",
                    "working_schedule": None,
                    "stated_responsibilities": ["incident response and service recovery"],
                },
                "inferred": {
                    "persona": "Reliability Engineer",
                    "career_stream": "professional_ic",
                    "career_level": "senior",
                    "leadership": {
                        "has_direct_reports": "not_stated",
                        "role_balance": "hands_on_specialist",
                        "people_management_signals": [],
                        "technical_leadership_signals": ["incident response and service recovery"],
                        "assessment_summary": "Individual contributor reliability role.",
                    },
                    "job_family": "Software Engineering",
                    "industry_domain": "Enterprise Software",
                    "employer_archetype": "enterprise_corporate",
                    "keywords": ["recovery", "incident"],
                    "expectations": "Concise evidence-backed CV",
                    "interpretation_notes": [],
                },
            }))
        if self.step == "DRAFTING":
            match = re.search(
                r"Evidence ID: ([^;]+); Source: (wiki/experiences/[^;]+);[^\]]+\] ([^\n]+)", prompt
            )
            if match is None:
                raise AssertionError("Drafter did not receive selected experience evidence")
            evidence_id, _, claim = match.groups()
            document = StructuredCVDocument(
                professional_summary="Experience in [[incident response]].",
                experience_roles=[CVRoleEntry(
                    title="placeholder", bullets=[claim], bullet_evidence_ids=[[evidence_id]],
                )],
            )
            return AIMessage(content=document.model_dump_json())
        if self.step == "AUDIT":
            return AIMessage(content='{"pass": true, "ats_score": {"total_score": 80}, "rewrite_checklist": []}')
        raise AssertionError(f"Unexpected raw model call: {self.step}")


def test_compiled_graph_preserves_selected_evidence_at_handoffs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Actual nodes pass a selected source-backed claim through drafting to final validation."""
    seen: dict[str, list[str]] = {}
    def factory(step: str, **kwargs: Any) -> FakeModel:
        _ = kwargs
        return FakeModel(step, seen)

    monkeypatch.setenv("CONFIG_FILE", str(ROOT / "evals/configs/semantic-generation.yaml"))
    monkeypatch.setattr(kb_config, "_wiki_dir_override", ROOT / "evals/fixtures/fictional_llm_wiki")
    monkeypatch.setattr(analysis_nodes, "get_model_for_step", factory)
    monkeypatch.setattr(nodes, "get_model_for_step", factory)
    monkeypatch.setattr(drafter, "get_model_for_step", factory)
    monkeypatch.setattr(selection_nodes, "get_model_for_step", factory)

    state = build_graph().invoke({
        "job_description": "Platform Reliability Engineer: incident response and service recovery.",
        "strategy_override": "emea", "track_override": "general-engineering",
        "compression_count": 0, "interactive": False,
    })
    selected = {item["id"]: item for item in state["selection_manifest"]["selected_evidence"]}
    role = state["structured_cv"]["experience_roles"][0]
    evidence_id = role["bullet_evidence_ids"][0][0]
    assert evidence_id in selected
    assert selected[evidence_id]["text"] == role["bullets"][0]
    assert selected[evidence_id]["source_ref"] in seen["DRAFTING"][0]
    assert state["structured_cv"]["professional_summary"] == "Experience in incident response."
    assert state["evidence_validation"]["status"] == "role_bullet_provenance_passed"
    assert len(seen["DRAFTING"]) == 1
    assert len(seen["AUDIT"]) == 1


def test_compiled_graph_stops_after_model_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed retrieval model call must not reach drafting or auditing."""
    seen: dict[str, list[str]] = {"fail_schemas": ["SkillBridgingOutput"]}

    def factory(step: str, **kwargs: Any) -> FakeModel:
        _ = kwargs
        return FakeModel(step, seen)

    monkeypatch.setenv("CONFIG_FILE", str(ROOT / "evals/configs/semantic-generation.yaml"))
    monkeypatch.setattr(kb_config, "_wiki_dir_override", ROOT / "evals/fixtures/fictional_llm_wiki")
    monkeypatch.setattr(analysis_nodes, "get_model_for_step", factory)
    monkeypatch.setattr(nodes, "get_model_for_step", factory)
    monkeypatch.setattr(drafter, "get_model_for_step", factory)
    monkeypatch.setattr(selection_nodes, "get_model_for_step", factory)

    with pytest.raises(RuntimeError, match="Structured LLM invocation failed") as exc:
        build_graph().invoke({
            "job_description": "Platform Reliability Engineer: incident response and service recovery.",
            "strategy_override": "emea", "track_override": "general-engineering",
            "compression_count": 0, "interactive": False,
        })
    assert isinstance(exc.value.__cause__, ConnectionError)
    assert len(seen["SkillBridgingOutput"]) == 1
    assert "DRAFTING" not in seen
    assert "AUDIT" not in seen
