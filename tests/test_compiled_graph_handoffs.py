"""Compiled-graph offline integration tests for node handoffs, routing, and failure propagation."""

from collections.abc import Callable
import json
from pathlib import Path
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
import pytest

import generation.analysis_nodes as analysis_nodes_module
import generation.drafter as drafter_module
import generation.evidence_nodes as evidence_nodes_module
import generation.graph as graph_module
import generation.nodes as nodes_module
import generation.pruning as pruning_module
import generation.selection_nodes as selection_nodes_module
import generation.strategy_selection as strategy_selection_module
from schemas.analysis_models import (
    InferredJobContext,
    JobAnalysis,
    LeadershipAssessment,
    RequirementMapperOutput,
    RequirementMapping,
    StatedJobFacts,
)
from schemas.cv_models import (
    BulletPhrasing,
    BulletRequirementMatch,
    BulletSupportLink,
    CompressionDecision,
    CompressionPlanOutput,
    ContactHeader,
    CVRoleEntry,
    DraftNarrativeOutput,
    ExperienceScoreOutput,
    RoleEvidenceMappingOutput,
    SkillBridgingOutput,
    SkillCategory,
    StructuredCVDocument,
)


class FaithfulStructuredModel(BaseChatModel):
    """Deterministic LangChain model double supporting both .invoke() and .with_structured_output()."""

    responder: Callable[[list[BaseMessage], Any | None], str]
    calls: list[str] = []

    def with_structured_output(self, schema: type[Any], **kwargs: Any) -> Any:
        """Validate structured output against the requested Pydantic schema."""
        _ = kwargs

        def _run(messages: list[BaseMessage]) -> Any:
            raw = self.responder(messages, schema)
            self.calls.append(schema.__name__)
            return schema.model_validate_json(raw)

        return RunnableLambda(_run)

    @property
    def _llm_type(self) -> str:
        return "faithful-structured-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        _ = stop, run_manager, kwargs
        self.calls.append("text")
        content = self.responder(messages, None)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


def _create_minimal_wiki(tmp_path: Path) -> Path:
    """Create a minimal canonical wiki directory for compiled-graph tests."""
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
    (tmp_path / "applications").mkdir(parents=True, exist_ok=True)

    (wiki / "profile.md").write_text(
        "---\nname: Alex Candidate\nlocation: Amsterdam\nemail: alex@example.com\n---\n",
        encoding="utf-8",
    )
    (wiki / "strategies" / "locations" / "emea.md").write_text(
        "---\ntype: strategy-location\nregions: [emea]\naliases: [europe, netherlands]\n"
        "is_fallback: true\nmax_pages: 1\npage_limit_mode: preferred\n"
        "section_order: [summary, skills, experience, education, languages]\n"
        "pdf_template: templates/base.css\n---\nFocus on concise metrics.\n",
        encoding="utf-8",
    )
    (wiki / "strategies" / "tracks" / "staff-principal.md").write_text(
        "---\ntype: strategy-track\ncareer_stream: professional_ic\n"
        "career_levels: [senior, lead_principal]\norg_culture: corporate\n"
        "concurrent_role_policy: primary_focus\n---\nStaff IC framing.\n",
        encoding="utf-8",
    )
    (wiki / "experiences" / "2022-acme-staff.md").write_text(
        "---\n"
        "type: experience\n"
        "title: Staff Software Engineer\n"
        "organization: '[[acme-corp]]'\n"
        "location: Amsterdam\n"
        "dates:\n"
        "  start: '2022-01-01'\n"
        "  end: Present\n"
        "employment_type: Permanent\n"
        "sources:\n"
        "  - raw/cv.pdf\n"
        "---\n\n"
        "## Key STAR Achievements\n\n"
        "- **PostgreSQL Optimization**: Reduced PostgreSQL p95 query latency by 40% across core billing APIs.\n",
        encoding="utf-8",
    )
    (wiki / "skills" / "databases.md").write_text(
        "---\ntype: skill-category\ntitle: Databases\n---\n- PostgreSQL\n- Python\n",
        encoding="utf-8",
    )
    return tmp_path


def _extract_selected_evidence_ids(prompt_text: str) -> list[str]:
    """Extract minted ev_... IDs from the drafter prompt."""
    ids: list[str] = []
    for token in prompt_text.split("[Evidence ID: "):
        if token.startswith("ev_"):
            ids.append(token.split(";", 1)[0].strip())
    return ids


def _patch_graph_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    wiki_dir: Path,
    step_models: dict[str, FaithfulStructuredModel],
) -> None:
    """Bind temporary wiki and per-step faithful model doubles across generation modules."""
    monkeypatch.setattr(graph_module, "get_coverage_selection_enabled", lambda: True)
    monkeypatch.setattr(nodes_module, "get_wiki_dir", lambda: wiki_dir)
    monkeypatch.setattr(strategy_selection_module, "get_wiki_dir", lambda: wiki_dir)
    monkeypatch.setattr(pruning_module, "_get_wiki_dir", lambda: wiki_dir)
    for module in (
        analysis_nodes_module,
        nodes_module,
        drafter_module,
        selection_nodes_module,
    ):
        monkeypatch.setattr(
            module,
            "get_model_for_step",
            lambda step, **kwargs: step_models[step],
        )
    monkeypatch.setattr(
        analysis_nodes_module,
        "get_step_config_summary",
        lambda step: {"step": step, "provider": "test", "model_name": "faithful-double", "reasoning_effort": None},
    )


def _sample_job_analysis(role: str = "Staff Engineer", employer: str = "TargetCo", slug: str = "targetco") -> str:
    return JobAnalysis(
        stated=StatedJobFacts(
            posting_organization_type="direct_employer",
            recruitment_agency_name=None,
            target_employer_name=employer,
            target_organization_slug=slug,
            unnamed_employer_descriptor=None,
            target_role=role,
            locations=["Amsterdam"],
            host_country="Netherlands",
            work_mode="hybrid",
            employment_contract="permanent",
            working_schedule=None,
            stated_responsibilities=["Optimize PostgreSQL queries"],
        ),
        inferred=InferredJobContext(
            persona="Staff Software Engineer specializing in PostgreSQL.",
            career_stream="professional_ic",
            career_level="lead_principal",
            leadership=LeadershipAssessment(
                has_direct_reports="explicit_no",
                role_balance="hands_on_tech_lead",
                people_management_signals=[],
                technical_leadership_signals=["Optimize PostgreSQL queries"],
                assessment_summary="Senior technical leadership without direct reports.",
            ),
            job_family="Software Engineering",
            industry_domain="Enterprise Software",
            employer_archetype="enterprise_corporate",
            keywords=["PostgreSQL", "Python"],
            expectations="Concise technical CV",
            interpretation_notes=[],
        ),
    ).model_dump_json()


def _mapper(messages: list[BaseMessage], schema: Any | None) -> str:
    """Deterministic REQUIREMENT_EXTRACTION / REQUIREMENT_MAPPING responder."""
    if schema is RoleEvidenceMappingOutput:
        ev_ids = sorted(set(re.findall(r"ev_[0-9a-f]+", str(messages[-1].content))))
        return RoleEvidenceMappingOutput(
            role_relevance_score=90,
            bullet_mappings=[
                BulletRequirementMatch(
                    evidence_id=ev_id,
                    supports=[
                        BulletSupportLink(
                            requirement_id="req_pg",
                            relevance_score=0.9,
                            support_strength="primary",
                            rationale="Direct PostgreSQL optimization evidence.",
                        )
                    ],
                )
                for ev_id in ev_ids
            ],
        ).model_dump_json()
    return RequirementMapperOutput(
        requirements=[
            RequirementMapping(
                id="req_pg",
                text="PostgreSQL query optimization",
                category="core_technical",
                stated_requirement_level="explicit_required",
                source_section=None,
                employer_label_text=None,
                priority="essential",
                weight=1.5,
                match_logic="all",
                alternatives=[],
                caveat=None,
                required_ownership="hands-on engineering",
                importance_rationale="Core database skill requested in JD.",
                keywords=["PostgreSQL"],
                source_text="PostgreSQL",
                additional_source_texts=[],
            )
        ],
        eligibility_constraints=[],
    ).model_dump_json()


def test_compiled_graph_happy_path_handoffs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify full compiled graph passes typed state end-to-end and passes provenance."""
    wiki_dir = _create_minimal_wiki(tmp_path)
    captured_evidence_ids: list[str] = []

    def _analyzer(messages: list[BaseMessage], schema: Any | None) -> str:
        _ = messages, schema
        return _sample_job_analysis()

    def _retrieval(messages: list[BaseMessage], schema: Any | None) -> str:
        _ = messages
        if schema is ExperienceScoreOutput:
            return ExperienceScoreOutput(score=90, justification="Strong PostgreSQL match").model_dump_json()
        return SkillBridgingOutput(mappings={"PostgreSQL": "PostgreSQL"}).model_dump_json()

    def _drafter(messages: list[BaseMessage], schema: Any | None) -> str:
        ids = _extract_selected_evidence_ids(str(messages[-1].content))
        captured_evidence_ids.extend(ids)
        if schema is DraftNarrativeOutput:
            return DraftNarrativeOutput(
                contact=ContactHeader(full_name="Alex Candidate", location="Amsterdam"),
                professional_summary="Staff Software Engineer focused on PostgreSQL performance.",
                skill_categories=[SkillCategory(category="Databases", skills=["PostgreSQL"])],
                bullet_phrasings=[
                    BulletPhrasing(
                        evidence_id=ids[0],
                        text="Reduced PostgreSQL p95 query latency by 40% across core billing APIs.",
                    )
                ],
            ).model_dump_json()
        doc = StructuredCVDocument(
            contact_header=ContactHeader(full_name="Alex Candidate", location="Amsterdam"),
            executive_summary="Staff Software Engineer focused on PostgreSQL performance.",
            key_skills=[SkillCategory(category="Databases", skills=["PostgreSQL"])],
            experience_roles=[
                CVRoleEntry(
                    title="Staff Software Engineer",
                    organization="Acme Corp",
                    location="Amsterdam",
                    dates_display="2022-01-01 - Present",
                    bullets=["Reduced PostgreSQL p95 query latency by 40% across core billing APIs."],
                    bullet_evidence_ids=[ids],
                )
            ],
        )
        return doc.model_dump_json()

    def _auditor(messages: list[BaseMessage], schema: Any | None) -> str:
        _ = messages, schema
        return json.dumps({
            "ats_scorecard": {
                "overall_score": 88,
                "keyword_match_score": 36,
                "impact_metrics_score": 27,
                "role_relevance_score": 16,
                "formatting_readability_score": 9,
                "matched_keywords": ["PostgreSQL"],
                "missing_keywords": [],
            },
            "status": "PASS",
            "critique": "Strong, grounded draft.",
            "revision_checklist": [],
        })

    step_models = {
        "ANALYSIS": FaithfulStructuredModel(responder=_analyzer),
        "REQUIREMENT_EXTRACTION": FaithfulStructuredModel(responder=_mapper),
        "RETRIEVAL": FaithfulStructuredModel(responder=_retrieval),
        "REQUIREMENT_MAPPING": FaithfulStructuredModel(responder=_mapper),
        "DRAFTING": FaithfulStructuredModel(responder=_drafter),
        "COMPRESSION": FaithfulStructuredModel(responder=lambda *_: "{}"),
        "AUDIT": FaithfulStructuredModel(responder=_auditor),
    }
    _patch_graph_dependencies(monkeypatch, wiki_dir, step_models)

    graph = graph_module.build_graph()
    result = graph.invoke({"job_description": "Seeking Staff Engineer with PostgreSQL expertise."})

    assert captured_evidence_ids
    assert result["selection_manifest"]["selected_evidence"]
    assert result["long_draft"]["synthesized_roles"][0]["organization"] == "Acme Corp"
    assert result["evidence_validation"]["status"] == "role_bullet_provenance_passed"
    assert result["hr_review_status"] in {"pass", "review_required"}
    assert isinstance(result["ats_scorecard"], dict)
    assert step_models["COMPRESSION"].calls == []


def test_compiled_graph_overflow_routes_through_compressor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify refiner -> compressor -> refiner -> evidence_validator -> auditor routing."""
    wiki_dir = _create_minimal_wiki(tmp_path)
    long_bullet = (
        "Reduced PostgreSQL p95 query latency by 40% across core billing APIs " + ("and services " * 300)
    ).strip()
    short_bullet = "Reduced PostgreSQL p95 query latency by 40% across core billing APIs."

    def _drafter(messages: list[BaseMessage], schema: Any | None) -> str:
        ids = _extract_selected_evidence_ids(str(messages[-1].content))
        if schema is DraftNarrativeOutput:
            return DraftNarrativeOutput(
                contact=ContactHeader(full_name="Alex Candidate"),
                professional_summary="Summary " * 120,
                skill_categories=[SkillCategory(category="Databases", skills=["PostgreSQL"])],
                bullet_phrasings=[BulletPhrasing(evidence_id=ids[0], text=long_bullet)],
            ).model_dump_json()
        return StructuredCVDocument(
            contact_header=ContactHeader(full_name="Alex Candidate"),
            executive_summary="Summary " * 120,
            key_skills=[SkillCategory(category="Databases", skills=["PostgreSQL"])],
            experience_roles=[
                CVRoleEntry(
                    title="Staff Software Engineer",
                    organization="Acme Corp",
                    bullets=[long_bullet],
                    bullet_evidence_ids=[ids],
                )
            ],
        ).model_dump_json()

    def _compressor(messages: list[BaseMessage], schema: Any | None) -> str:
        prompt_text = str(messages[-1].content)
        ids = sorted(set(re.findall(r"ev_[0-9a-f]+", prompt_text)))
        if schema is CompressionPlanOutput:
            return CompressionPlanOutput(
                professional_summary="Staff Software Engineer focused on PostgreSQL.",
                rewrites=[BulletPhrasing(evidence_id=ids[0], text=short_bullet)],
            ).model_dump_json()
        return StructuredCVDocument(
            contact_header=ContactHeader(full_name="Alex Candidate"),
            executive_summary="Staff Software Engineer focused on PostgreSQL.",
            key_skills=[SkillCategory(category="Databases", skills=["PostgreSQL"])],
            experience_roles=[
                CVRoleEntry(
                    title="Staff Software Engineer",
                    organization="Wrong Org That Validator Must Catch Or Canonicalize",
                    bullets=[short_bullet],
                    bullet_evidence_ids=[ids],
                )
            ],
            compression_manifest=[
                CompressionDecision(
                    action="retained",
                    original_claims=[long_bullet],
                    resulting_claim=short_bullet,
                    evidence_ids=ids,
                    reason="Fit 1-page budget.",
                )
            ],
        ).model_dump_json()

    step_models = {
        "ANALYSIS": FaithfulStructuredModel(responder=lambda *_: _sample_job_analysis()),
        "REQUIREMENT_EXTRACTION": FaithfulStructuredModel(responder=_mapper),
        "RETRIEVAL": FaithfulStructuredModel(
            responder=lambda _, schema: (
                ExperienceScoreOutput(score=90, justification="Match").model_dump_json()
                if schema is ExperienceScoreOutput
                else SkillBridgingOutput(mappings={}).model_dump_json()
            )
        ),
        "REQUIREMENT_MAPPING": FaithfulStructuredModel(responder=_mapper),
        "DRAFTING": FaithfulStructuredModel(responder=_drafter),
        "COMPRESSION": FaithfulStructuredModel(responder=_compressor),
        "AUDIT": FaithfulStructuredModel(
            responder=lambda *_: json.dumps(
                {
                    "pass": True,
                    "ats_score": {
                        "skills_match": {"score": 45, "max": 50, "justification": "Strong match."},
                        "outcomes_impact": {"score": 25, "max": 30, "justification": "Strong metrics."},
                        "domain_context": {"score": 18, "max": 20, "justification": "Good fit."},
                        "total_score": 88,
                    },
                    "rewrite_checklist": [],
                }
            )
        ),
    }
    _patch_graph_dependencies(monkeypatch, wiki_dir, step_models)

    graph = graph_module.build_graph()
    result = graph.invoke({"job_description": "PostgreSQL Staff Engineer"})
    assert result["evidence_validation"]["status"] == "role_bullet_provenance_passed"
    assert result["structured_cv"]["experience_roles"][0]["organization"] == "Acme Corp"
    assert step_models["COMPRESSION"].calls == ["CompressionPlanOutput"]
    assert len(step_models["AUDIT"].calls) == 1


def test_compiled_graph_stops_on_drafter_failure_with_no_downstream_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify node failure aborts graph execution with zero downstream validator/auditor calls."""
    wiki_dir = _create_minimal_wiki(tmp_path)
    validator_calls: list[int] = []

    def _spy_validator(state: Any) -> dict[str, Any]:
        validator_calls.append(1)
        return evidence_nodes_module.node_evidence_validator(state)

    monkeypatch.setattr(graph_module, "node_evidence_validator", _spy_validator)

    def _failing_drafter(*_: Any) -> str:
        raise RuntimeError("drafter provider timeout")

    step_models = {
        "ANALYSIS": FaithfulStructuredModel(responder=lambda *_: _sample_job_analysis()),
        "REQUIREMENT_EXTRACTION": FaithfulStructuredModel(responder=_mapper),
        "RETRIEVAL": FaithfulStructuredModel(
            responder=lambda _, schema: (
                ExperienceScoreOutput(score=90, justification="Match").model_dump_json()
                if schema is ExperienceScoreOutput
                else SkillBridgingOutput(mappings={}).model_dump_json()
            )
        ),
        "REQUIREMENT_MAPPING": FaithfulStructuredModel(responder=_mapper),
        "DRAFTING": FaithfulStructuredModel(responder=_failing_drafter),
        "COMPRESSION": FaithfulStructuredModel(responder=lambda *_: "{}"),
        "AUDIT": FaithfulStructuredModel(responder=lambda *_: "{}"),
    }
    _patch_graph_dependencies(monkeypatch, wiki_dir, step_models)

    graph = graph_module.build_graph()
    with pytest.raises(RuntimeError, match="Structured LLM invocation failed"):
        graph.invoke({"job_description": "PostgreSQL Staff Engineer"})

    assert validator_calls == []
    assert step_models["COMPRESSION"].calls == []
    assert step_models["AUDIT"].calls == []
