"""Unit tests for the generation pipeline nodes and orchestration logic."""

from pathlib import Path
from typing import Any, cast
from unittest.mock import patch, MagicMock
import pytest
from langchain_core.messages import AIMessage

# Ensure src is in python path
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))

from generation.nodes import (
    node_analyzer,
    node_retriever,
    node_drafter,
    node_refiner,
    node_auditor,
)
from generation.evidence_nodes import node_evidence_validator
from generation.state import CVPipelineState


class TestGenerationNodes:
    """Deterministic offline unit tests for CV Generation Nodes."""

    @patch("generation.nodes.discover_available_strategies", return_value=(["us", "uk"], ["staff-principal"]))
    @patch("generation.nodes.node_requirement_extractor", return_value={"requirements": []})
    @patch("generation.nodes.get_wiki_dir")
    @patch("generation.analysis_nodes.get_step_config_summary", return_value={"step": "ANALYSIS", "provider": "openai", "model_name": "test", "reasoning_effort": None})
    @patch("generation.analysis_nodes.get_model_for_step")
    @patch("generation.analysis_nodes.load_prompt")
    def test_node_analyzer_success(
        self, mock_load_prompt, mock_get_model, _mock_meta, mock_get_wiki_dir, _mock_reqs, _mock_discover
    ):
        """Test node_analyzer delegates to job_analyzer and reconciles location and track."""
        mock_load_prompt.return_value = "System template with {JOB_DESCRIPTION}"
        mock_wiki = MagicMock()
        mock_strategy_dir = MagicMock()
        mock_strategy_dir.exists.return_value = True
        mock_file1 = MagicMock()
        mock_file1.stem = "strategy-us"
        mock_file2 = MagicMock()
        mock_file2.stem = "strategy-uk"
        mock_strategy_dir.glob.return_value = [mock_file1, mock_file2]
        mock_wiki.__truediv__.return_value.__truediv__.return_value = mock_strategy_dir
        mock_get_wiki_dir.return_value = mock_wiki

        mock_llm = MagicMock()
        mock_response = AIMessage(
            content=(
                '{"stated": {"posting_organization_type": "direct_employer", "recruitment_agency_name": null, '
                '"target_employer_name": "ExampleTech", "target_organization_slug": "exampletech", '
                '"unnamed_employer_descriptor": null, '
                '"target_role": "Architect", "locations": ["London"], "host_country": "United Kingdom", '
                '"work_mode": "hybrid", "employment_contract": "permanent", "working_schedule": null, '
                '"stated_responsibilities": ["Lead AI architecture"]}, '
                '"inferred": {"persona": "AI Leader", "career_stream": "professional_ic", '
                '"career_level": "lead_principal", "leadership": {"has_direct_reports": "explicit_no", '
                '"role_balance": "hands_on_tech_lead", '
                '"people_management_signals": [], "technical_leadership_signals": ["Lead AI architecture"], '
                '"assessment_summary": "Technical leadership."}, "job_family": "Software Engineering", '
                '"industry_domain": "Enterprise Software", "employer_archetype": "enterprise_corporate", '
                '"keywords": ["python", "AI"], "expectations": "Premium", "interpretation_notes": []}}'
            )
        )
        mock_llm.invoke.return_value = mock_response
        mock_get_model.return_value = mock_llm

        state: CVPipelineState = {
            "job_description": "We need a python AI leader in London.",
            "target_persona": "",
            "target_region": "",
            "target_locations": [],
            "cv_expectations": "",
            "primary_keywords": [],
            "selected_entries": [],
            "education_entries": [],
            "skills_entries": [],
            "strategy_info": "",
            "pdf_template": "",
            "draft_cv": "",
            "audit_feedback": "",
            "refiner_feedback": "",
            "iteration_count": 0,
            "strategy_override": "",
            "projects_entries": [],
            "published_works_entries": [],
            "notes_entries": [],
            "few_shot_examples": [],
            "skill_bridging_map": {},
            "target_organization_slug": "",
            "target_role": "",
            "strategy_metadata": cast(Any, {}),
            "languages_entries": [],
        }

        result = node_analyzer(state)
        assert result["target_persona"] == "AI Leader"
        assert result["primary_keywords"] == ["python", "AI"]
        assert result["target_region"] == "uk"
        assert result["target_locations"] == ["London"]
        assert result["cv_expectations"] == "Premium"
        assert result["target_organization_slug"] == "exampletech"
        assert result["target_role"] == "Architect"
        assert "job_analysis" in result

    @patch("generation.nodes.node_requirement_extractor", return_value={"requirements": []})
    @patch("generation.nodes.get_wiki_dir")
    @patch("generation.analysis_nodes.get_step_config_summary", return_value={"step": "ANALYSIS", "provider": "openai", "model_name": "test", "reasoning_effort": None})
    @patch("generation.analysis_nodes.get_model_for_step")
    @patch("generation.analysis_nodes.load_prompt")
    def test_node_analyzer_with_track(self, mock_load_prompt, mock_get_model, _mock_meta, mock_get_wiki_dir, _mock_reqs):
        """Test node_analyzer honors track_override."""
        mock_load_prompt.return_value = "template"
        mock_wiki = MagicMock()
        mock_wiki.__truediv__.return_value.__truediv__.return_value.exists.return_value = False
        mock_get_wiki_dir.return_value = mock_wiki

        mock_llm = MagicMock()
        mock_response = AIMessage(
            content=(
                '{"stated": {"posting_organization_type": "direct_employer", "recruitment_agency_name": null, '
                '"target_employer_name": "Stripe", "target_organization_slug": "stripe", '
                '"unnamed_employer_descriptor": null, '
                '"target_role": "Staff Engineer", "locations": [], "host_country": null, '
                '"work_mode": "unspecified", "employment_contract": "unspecified", "working_schedule": null, '
                '"stated_responsibilities": []}, '
                '"inferred": {"persona": "Staff SWE", "career_stream": "professional_ic", '
                '"career_level": "lead_principal", "leadership": {"has_direct_reports": "explicit_no", '
                '"role_balance": "hands_on_tech_lead", '
                '"people_management_signals": [], "technical_leadership_signals": [], '
                '"assessment_summary": "IC track."}, "job_family": "Software Engineering", '
                '"industry_domain": null, "employer_archetype": "scaleup_growth", '
                '"keywords": ["python"], "expectations": null, "interpretation_notes": []}}'
            )
        )
        mock_llm.invoke.return_value = mock_response
        mock_get_model.return_value = mock_llm

        state: CVPipelineState = {
            "job_description": "Staff Engineer role",
            "target_persona": "",
            "target_region": "",
            "target_locations": [],
            "cv_expectations": "",
            "primary_keywords": [],
            "selected_entries": [],
            "education_entries": [],
            "skills_entries": [],
            "strategy_info": "",
            "pdf_template": "",
            "draft_cv": "",
            "audit_feedback": "",
            "refiner_feedback": "",
            "iteration_count": 0,
            "strategy_override": "",
            "track_override": "executive",
            "projects_entries": [],
            "published_works_entries": [],
            "notes_entries": [],
            "few_shot_examples": [],
            "skill_bridging_map": {},
            "target_organization_slug": "",
            "target_role": "",
            "strategy_metadata": cast(Any, {}),
            "languages_entries": [],
        }

        result_override = node_analyzer(state)
        assert result_override["target_track"] == "executive"

    @patch("generation.nodes.get_strategy_default", return_value="emea")
    @patch("generation.nodes.get_wiki_dir")
    @patch("generation.analysis_nodes.get_model_for_step")
    @patch("generation.analysis_nodes.load_prompt")
    def test_node_analyzer_fallback(self, mock_load_prompt, mock_get_model, mock_get_wiki_dir, _mock_default):
        """Test node_analyzer fails fast on JSON parsing failure."""
        mock_load_prompt.return_value = "template"
        mock_wiki = MagicMock()
        mock_wiki.__truediv__.return_value.__truediv__.return_value.exists.return_value = False
        mock_get_wiki_dir.return_value = mock_wiki

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="invalid-json-text")
        mock_get_model.return_value = mock_llm

        state: CVPipelineState = {
            "job_description": "We need a python AI leader in London.",
            "target_persona": "",
            "target_region": "",
            "target_locations": [],
            "cv_expectations": "",
            "primary_keywords": [],
            "selected_entries": [],
            "education_entries": [],
            "skills_entries": [],
            "strategy_info": "",
            "pdf_template": "",
            "draft_cv": "",
            "audit_feedback": "",
            "refiner_feedback": "",
            "iteration_count": 0,
            "strategy_override": "",
            "projects_entries": [],
            "published_works_entries": [],
            "notes_entries": [],
            "few_shot_examples": [],
            "skill_bridging_map": {},
            "target_organization_slug": "",
            "target_role": "",
            "strategy_metadata": cast(Any, {}),
            "languages_entries": [],
        }

        with pytest.raises(ValueError, match="Job analyzer output failed strict JobAnalysis validation") as exc:
            node_analyzer(state)
        assert exc.value.__cause__ is not None

    @patch("generation.nodes.node_requirement_extractor", return_value={"requirements": []})
    @patch("generation.nodes.get_wiki_dir")
    @patch("generation.analysis_nodes.get_step_config_summary", return_value={"step": "ANALYSIS", "provider": "openai", "model_name": "test", "reasoning_effort": None})
    @patch("generation.analysis_nodes.get_model_for_step")
    @patch("generation.analysis_nodes.load_prompt")
    def test_node_analyzer_strategy_override(self, mock_load_prompt, mock_get_model, _mock_meta, mock_get_wiki_dir, _mock_reqs):
        """Test node_analyzer honors strategy_override."""
        mock_load_prompt.return_value = "template"
        mock_wiki = MagicMock()
        mock_wiki.__truediv__.return_value.__truediv__.return_value.exists.return_value = False
        mock_get_wiki_dir.return_value = mock_wiki

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(
            content=(
                '{"stated": {"posting_organization_type": "unknown", "recruitment_agency_name": null, '
                '"target_employer_name": null, "target_organization_slug": null, '
                '"unnamed_employer_descriptor": null, '
                '"target_role": "Staff", "locations": [], "host_country": null, '
                '"work_mode": "unspecified", "employment_contract": "unspecified", "working_schedule": null, '
                '"stated_responsibilities": []}, '
                '"inferred": {"persona": "Staff", "career_stream": "professional_ic", '
                '"career_level": "lead_principal", "leadership": {"has_direct_reports": "not_stated", '
                '"role_balance": "hands_on_tech_lead", '
                '"people_management_signals": [], "technical_leadership_signals": [], '
                '"assessment_summary": "IC."}, "job_family": null, "industry_domain": null, '
                '"employer_archetype": "unspecified", "keywords": ["Python"], "expectations": null, '
                '"interpretation_notes": []}}'
            )
        )
        mock_get_model.return_value = mock_llm

        state: CVPipelineState = {
            "job_description": "JD",
            "target_persona": "",
            "target_region": "",
            "target_locations": [],
            "cv_expectations": "",
            "primary_keywords": [],
            "selected_entries": [],
            "education_entries": [],
            "skills_entries": [],
            "strategy_info": "",
            "pdf_template": "",
            "draft_cv": "",
            "audit_feedback": "",
            "refiner_feedback": "",
            "iteration_count": 0,
            "strategy_override": "eu",
            "projects_entries": [],
            "published_works_entries": [],
            "notes_entries": [],
            "few_shot_examples": [],
            "skill_bridging_map": {},
            "target_organization_slug": "",
            "target_role": "",
            "strategy_metadata": cast(Any, {}),
            "languages_entries": [],
        }

        result = node_analyzer(state)
        assert result["target_region"] == "eu"

    @patch("generation.nodes.retrieve_languages")
    @patch("generation.skills_helper.get_compact_skills_list")
    @patch("generation.nodes.get_wiki_dir")
    @patch("generation.nodes.get_model_for_step")
    @patch("generation.nodes.retrieve_raw_experiences")
    @patch("generation.nodes.retrieve_and_deduplicate_education")
    @patch("generation.nodes.retrieve_and_score_projects")
    @patch("generation.nodes.retrieve_and_score_published_works")
    @patch("generation.nodes.retrieve_and_score_notes")
    @patch("generation.nodes.retrieve_few_shots")
    @patch("generation.nodes.generate_skill_bridging_map")
    @patch("generation.nodes.resolve_regional_strategy")
    @patch("generation.nodes.get_subject_info")
    def test_node_retriever_success(
        self,
        mock_get_subject_info,
        mock_resolve_strategy,
        mock_generate_bridge,
        mock_retrieve_few_shots,
        mock_retrieve_notes,
        mock_retrieve_patents,
        mock_retrieve_projects,
        mock_retrieve_education,
        mock_retrieve_experiences,
        mock_get_model,
        mock_get_wiki_dir,
        mock_get_compact_skills,
        mock_retrieve_languages,
    ):
        """Test node_retriever pulls and formats all relevant files."""
        mock_get_wiki_dir.return_value = Path("mock-wiki")
        mock_get_model.return_value = MagicMock()

        mock_retrieve_experiences.return_value = (
            ["exp1", "exp2"],
            ["intel-corporation"],
        )
        mock_retrieve_education.return_value = ["edu1"]
        mock_retrieve_projects.return_value = ["proj1"]
        mock_retrieve_patents.return_value = ["pat1"]
        mock_retrieve_notes.return_value = ["note1"]
        mock_retrieve_few_shots.return_value = ["shot1"]
        mock_generate_bridge.return_value = {"python": "advanced python"}
        mock_resolve_strategy.return_value = (
            "strategy detail text",
            "pdf-template-path",
        )
        mock_get_subject_info.return_value = "Name: John Doe\nEmail: john@doe.com"

        mock_get_compact_skills.return_value = ["skill1"]
        mock_retrieve_languages.return_value = ["English (Fluent)"]

        if True:
            state: CVPipelineState = {
                "job_description": "JD",
                "target_persona": "Persona",
                "target_locations": ["London"],
                "cv_expectations": "Standard",
                "primary_keywords": ["python"],
                "target_region": "us",
                "selected_entries": [],
                "education_entries": [],
                "skills_entries": [],
                "strategy_info": "",
                "pdf_template": "",
                "draft_cv": "",
                "audit_feedback": "",
                "refiner_feedback": "",
                "iteration_count": 0,
                "strategy_override": "",
                "projects_entries": [],
                "published_works_entries": [],
                "notes_entries": [],
                "few_shot_examples": [],
                "skill_bridging_map": {},
                "target_organization_slug": "",
                "target_role": "",
                "strategy_metadata": cast(Any, {}),
                "languages_entries": [],
            }

            result = node_retriever(state)
            assert result["selected_entries"] == ["exp1", "exp2"]
            assert result["education_entries"] == ["edu1"]
            assert result["projects_entries"] == ["proj1"]
            assert result["published_works_entries"] == ["pat1"]
            assert result["notes_entries"] == ["note1"]
            assert result["few_shot_examples"] == ["shot1"]
            assert result["skill_bridging_map"] == {"python": "advanced python"}
            assert result["pdf_template"] == "pdf-template-path"
            assert "Name: John Doe" in result["strategy_info"]
            assert "strategy detail text" in result["strategy_info"]

    @patch("generation.drafter.get_model_for_step")
    @patch("generation.drafter.load_prompt")
    @patch("generation.drafter.invoke_drafter_llm_with_fallback")
    @patch("generation.drafter.format_experience_headers")
    def test_node_drafter_success(
        self,
        mock_sort_entries,
        mock_invoke_fallback,
        mock_load_prompt,
        mock_get_model,
    ):
        """Test node_drafter invokes LLM with formatted prompts and returns drafted CV."""
        mock_get_model.return_value = MagicMock()
        mock_load_prompt.side_effect = [
            "system instructions",
            "user {job_description} {feedback_instruction} {strategy_info} {skill_bridge_text} {few_shots_text} {chronological_entries_text} {projects_text} {patents_text} {notes_text} {education_text} {skills_text}",
        ]

        mock_sort_entries.return_value = "Sorted experiences list"
        from schemas.cv_models import StructuredCVDocument

        mock_invoke_fallback.return_value = AIMessage(content=StructuredCVDocument().model_dump_json())

        state: CVPipelineState = {
            "job_description": "Python dev",
            "target_persona": "Persona",
            "target_locations": ["London"],
            "cv_expectations": "Standard",
            "primary_keywords": ["python"],
            "target_region": "us",
            "selected_entries": ["exp1"],
            "education_entries": ["edu1"],
            "skills_entries": ["skill1"],
            "strategy_info": "Strategy info",
            "pdf_template": "",
            "draft_cv": "",
            "audit_feedback": "Audit fix list",
            "refiner_feedback": "Compress length",
            "iteration_count": 0,
            "strategy_override": "",
            "projects_entries": ["proj1"],
            "published_works_entries": ["pat1"],
            "notes_entries": ["note1"],
            "few_shot_examples": ["shot1"],
            "skill_bridging_map": {"python": "expert"},
            "target_organization_slug": "",
            "target_role": "",
            "strategy_metadata": cast(Any, {}),
            "languages_entries": [],
        }

        result = node_drafter(state)
        assert result["draft_cv"].endswith("\n")
        assert result["structured_cv"] == StructuredCVDocument().model_dump()

    def test_node_evidence_validator_records_verified_references(self):
        from schemas.cv_models import CVRoleEntry, StructuredCVDocument

        cv = StructuredCVDocument(
            experience_roles=[
                CVRoleEntry(
                    title="Engineer",
                    bullets=["Reduced latency."],
                    bullet_evidence_ids=[["ev_latency"]],
                )
            ]
        )
        state = CVPipelineState(
            structured_cv=cv.model_dump(),
            selected_entries=["--- CAREER ENTRY: engineer.md ---\n---\ntitle: Engineer\n---\n- Reduced latency.\n"],
            selection_manifest={
                "selected_evidence": [
                    {
                        "id": "ev_latency",
                        "source_ref": "wiki/experiences/engineer#achievement-1",
                        "source_files": ["review.pdf"],
                    }
                ]
            },
        )
        result = node_evidence_validator(state)
        assert result["evidence_validation"] == {
            "status": "role_bullet_provenance_passed",
            "scope": "experience and earlier-career bullet IDs, numeric entailment, and selected non-role projects/patents",
            "selected_evidence_count": 1,
            "role_bullet_count": 1,
            "checked_reference_count": 1,
        }

    def test_node_refiner_long(self):
        """Test node_refiner sets feedback when CV is too long."""
        state: CVPipelineState = {
            "job_description": "",
            "target_persona": "",
            "target_region": "",
            "target_locations": [],
            "cv_expectations": "",
            "primary_keywords": [],
            "selected_entries": [],
            "education_entries": [],
            "skills_entries": [],
            "strategy_info": "",
            "pdf_template": "",
            "draft_cv": "A" * 9000,  # Too long (> 8500 chars)
            "audit_feedback": "",
            "refiner_feedback": "",
            "iteration_count": 0,
            "strategy_override": "",
            "projects_entries": [],
            "published_works_entries": [],
            "notes_entries": [],
            "few_shot_examples": [],
            "skill_bridging_map": {},
            "target_organization_slug": "",
            "target_role": "",
            "strategy_metadata": cast(Any, {}),
            "languages_entries": [],
        }

        result = node_refiner(state)
        res_dict = result.update if (hasattr(result, "update") and isinstance(result.update, dict)) else result
        assert "DENSITY ERROR: The CV is too long" in res_dict["refiner_feedback"]

    def test_node_refiner_short(self):
        """Test node_refiner returns empty feedback when CV length is acceptable."""
        state: CVPipelineState = {
            "job_description": "",
            "target_persona": "",
            "target_region": "",
            "target_locations": [],
            "cv_expectations": "",
            "primary_keywords": [],
            "selected_entries": [],
            "education_entries": [],
            "skills_entries": [],
            "strategy_info": "",
            "pdf_template": "",
            "draft_cv": "A" * 5000,  # Acceptable length (< 8500 chars)
            "audit_feedback": "",
            "refiner_feedback": "",
            "iteration_count": 0,
            "strategy_override": "",
            "projects_entries": [],
            "published_works_entries": [],
            "notes_entries": [],
            "few_shot_examples": [],
            "skill_bridging_map": {},
            "target_organization_slug": "",
            "target_role": "",
            "strategy_metadata": cast(Any, {}),
            "languages_entries": [],
        }

        result = node_refiner(state)
        res_dict = result.update if (hasattr(result, "update") and isinstance(result.update, dict)) else result
        assert res_dict["refiner_feedback"] == ""

    @patch("generation.nodes.get_model_for_step")
    @patch("generation.nodes.load_prompt")
    def test_node_auditor_success(self, mock_load_prompt, mock_get_model):
        """Test node_auditor retains the full advisory critique and increments its review count."""
        mock_load_prompt.return_value = "auditor template {job_description} {draft_cv}"
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="AUDIT FEEDBACK TEXT")
        mock_get_model.return_value = mock_llm

        state: CVPipelineState = {
            "job_description": "JD",
            "target_persona": "",
            "target_region": "",
            "target_locations": [],
            "cv_expectations": "",
            "primary_keywords": [],
            "selected_entries": [],
            "education_entries": [],
            "skills_entries": [],
            "strategy_info": "",
            "pdf_template": "",
            "draft_cv": "DRAFT",
            "audit_feedback": "",
            "refiner_feedback": "",
            "iteration_count": 1,
            "strategy_override": "",
            "projects_entries": [],
            "published_works_entries": [],
            "notes_entries": [],
            "few_shot_examples": [],
            "skill_bridging_map": {},
            "target_organization_slug": "",
            "target_role": "",
            "strategy_metadata": cast(Any, {}),
            "languages_entries": [],
        }

        result = node_auditor(state)
        res_dict = result.update if (hasattr(result, "update") and isinstance(result.update, dict)) else result
        assert res_dict["audit_feedback"] == "AUDIT FEEDBACK TEXT"
        assert res_dict["hr_review_critique"] == "AUDIT FEEDBACK TEXT"
        assert res_dict["hr_review_status"] == "review_required"
        assert res_dict["iteration_count"] == 2

    @patch("generation.nodes.get_model_for_step")
    @patch("generation.nodes.load_prompt")
    def test_node_auditor_includes_verified_languages_in_prompt(self, mock_load_prompt, mock_get_model) -> None:
        """Verify node_auditor passes wiki languages_entries into the candidate_skills prompt block."""
        mock_load_prompt.return_value = "Skills:\n{candidate_skills}\nDraft:\n{draft_cv}"
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content='{"pass": true, "ats_score": {"skills_match": {"score": 45, "max": 50, "justification": "ok"}, "outcomes_impact": {"score": 25, "max": 30, "justification": "ok"}, "domain_context": {"score": 18, "max": 20, "justification": "ok"}, "total_score": 88}, "rewrite_checklist": []}')
        mock_get_model.return_value = mock_llm

        state: CVPipelineState = {
            "job_description": "JD",
            "skills_entries": ["Python, Kubernetes"],
            "languages_entries": ["- **English**: Proficient (C1)", "- **Dutch**: Beginner"],
            "draft_cv": "# Alex Mercer\n\n## Languages\n- **English:** Advanced Professional Proficiency (C1)",
            "strategy_info": "",
            "strategy_metadata": cast(Any, {}),
        }
        node_auditor(state)
        prompt_sent = mock_llm.invoke.call_args[0][0][0].content
        assert "Verified Candidate Languages" in prompt_sent
        assert "Proficient (C1)" in prompt_sent
        assert "Dutch" in prompt_sent

    @patch("generation.nodes.get_model_for_step")
    @patch("generation.nodes.load_prompt")
    def test_node_auditor_routes_to_reviser_once_then_ends(self, mock_load_prompt, mock_get_model) -> None:
        """Verify node_auditor routes to reviser once when checklist is non-empty, then ends."""
        mock_load_prompt.return_value = "auditor {job_description} {draft_cv}"
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(
            content=(
                '{"pass": true, "ats_score": {"skills_match": {"score": 42, "max": 50, "justification": "ok"}, '
                '"outcomes_impact": {"score": 23, "max": 30, "justification": "ok"}, '
                '"domain_context": {"score": 16, "max": 20, "justification": "ok"}, "total_score": 81}, '
                '"rewrite_checklist": ["Tighten summary scope."]}'
            )
        )
        mock_get_model.return_value = mock_llm

        base_state: CVPipelineState = {
            "job_description": "JD",
            "skills_entries": ["Python"],
            "draft_cv": "# Alex Mercer\n\n## Summary\nExperienced engineer.",
            "strategy_info": "",
            "strategy_metadata": cast(Any, {}),
            "audit_revision_count": 0,
        }
        cmd_first = node_auditor(base_state)
        assert getattr(cmd_first, "goto", None) == "reviser"

        second_state = dict(base_state)
        second_state["audit_revision_count"] = 1
        cmd_second = node_auditor(cast(CVPipelineState, second_state))
        assert getattr(cmd_second, "goto", None) == "__end__"

    @patch("generation.drafter.get_model_for_step")
    def test_node_reviser_applies_narrative_and_preserves_locked_evidence(self, mock_get_model) -> None:
        """Verify node_reviser updates summary/phrasings while keeping locked roles and evidence IDs."""
        from generation.drafter import node_reviser
        from schemas.cv_models import BulletPhrasing, ContactHeader, DraftNarrativeOutput

        mock_llm = MagicMock()
        revised_narrative = DraftNarrativeOutput(
            contact=ContactHeader(full_name="Alex Mercer", location="Utrecht", phone="000", email="a@example.com"),
            professional_summary="Revised concise summary aligned to audit feedback.",
            bullet_phrasings=[
                BulletPhrasing(
                    evidence_id="ev_1",
                    text="Built Kubernetes GitOps platform cutting deployment times by 40%.",
                )
            ],
        )
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = revised_narrative
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_model.return_value = mock_llm

        state: CVPipelineState = {
            "job_description": "Platform Architect",
            "draft_cv": "# Alex Mercer\n\n## Professional Summary\nOld summary.",
            "audit_feedback": "1. Tighten summary scope.",
            "selected_entries": [
                "--- CAREER ENTRY: northstar.md | START_DATE: 2024-04-01 ---\n"
                "---\ntitle: Platform Architect\norganization: Northstar Systems\n"
                "location: Utrecht\nstart: 2024-04-01\nend: Present\n---\n"
                "## Achievements\n- Built Kubernetes GitOps platform cutting deployment times by 40%.\n"
            ],
            "selection_manifest": {
                "selected_evidence": [
                    {
                        "id": "ev_1",
                        "source_ref": "wiki/experiences/northstar#achievement-1",
                        "source_files": ["cv.pdf"],
                        "source_type": "experience",
                        "role_or_project": "Platform Architect",
                        "text": "Built Kubernetes GitOps platform cutting deployment times by 40%.",
                    }
                ]
            },
            "long_draft": {
                "synthesized_roles": [
                    {
                        "role_slug": "northstar",
                        "title": "Platform Architect",
                        "organization": "Northstar Systems",
                        "location": "Utrecht",
                        "dates_display": "Apr 2024 - Present",
                        "is_old_role": False,
                        "bullets": [
                            {
                                "text": "Old verbose Kubernetes bullet cutting deployment times by 40%.",
                                "evidence_ids": ["ev_1"],
                            }
                        ],
                    }
                ],
                "selected_non_role_entities": [],
            },
            "audit_revision_count": 0,
            "compression_count": 1,
        }
        res = node_reviser(state)
        assert res["audit_revision_count"] == 1
        assert res["compression_count"] == 0
        assert "Revised concise summary aligned to audit feedback." in res["draft_cv"]
        assert res["structured_cv"]["experience_roles"][0]["bullet_evidence_ids"] == [["ev_1"]]

    def test_reconcile_location_and_track_strategies(self) -> None:
        """Verify deterministic reconciliation of country strategy and IC vs management/executive track."""
        from generation.strategy import reconcile_location_strategy, reconcile_track_strategy

        avail_locs = ["emea", "germany", "ireland", "netherlands", "us-tech"]
        avail_tracks = [
            "engineering-management",
            "executive",
            "general-engineering",
            "staff-principal",
            "startup-founding-engineer",
        ]

        # Specific country overrides broad 'emea' even when team name mentions EMEA
        assert (
            reconcile_location_strategy(
                "emea",
                ["Hilversum, North Holland, Netherlands"],
                "Nike\nSenior Software Engineer - Marketplace Technology, EMEA\nHilversum, North Holland, Netherlands",
                avail_locs,
            )
            == "netherlands"
        )
        assert (
            reconcile_location_strategy(
                "emea",
                ["Amsterdam, Netherlands"],
                "ClickHouse\nSenior Software Engineer\nAmsterdam, North Holland, Netherlands",
                avail_locs,
            )
            == "netherlands"
        )
        # IC roles must never be misclassified as executive or engineering-management
        assert (
            reconcile_track_strategy("executive", "Senior Software Engineer - Cloud Partner Integrations", avail_tracks)
            == "general-engineering"
        )
        assert (
            reconcile_track_strategy("engineering-management", "Senior Software Solutions Engineer", avail_tracks)
            == "general-engineering"
        )
        assert (
            reconcile_track_strategy("engineering-management", "Staff Platform Engineer", avail_tracks)
            == "staff-principal"
        )
        assert reconcile_track_strategy("engineering-management", "Unit Lead Cloud Unit", avail_tracks) == "executive"
        assert (
            reconcile_track_strategy("general-engineering", "Senior Engineering Manager", avail_tracks)
            == "engineering-management"
        )

    def test_domain_agnostic_hr_job_architecture_for_non_tech_roles(self, tmp_path: Path) -> None:
        """Verify 4-Axis HR Job Architecture & dynamic frontmatter matching works for non-tech professions."""
        from generation.strategy import reconcile_location_strategy, reconcile_track_strategy

        loc_dir = tmp_path / "wiki" / "strategies" / "locations"
        loc_dir.mkdir(parents=True)
        (loc_dir / "france.md").write_text("---\nregions: [France, Paris, Lyon]\n---\n# France\n", encoding="utf-8")
        (loc_dir / "emea.md").write_text("---\nregions: [EMEA, Europe]\n---\n# EMEA\n", encoding="utf-8")

        track_dir = tmp_path / "wiki" / "strategies" / "tracks"
        track_dir.mkdir(parents=True)
        (track_dir / "clinical-specialist.md").write_text(
            "---\ncareer_stream: professional_ic\ntitle: Clinical Specialist\n---\n", encoding="utf-8"
        )
        (track_dir / "medical-director.md").write_text(
            "---\ncareer_stream: executive\ntitle: Medical Director\n---\n", encoding="utf-8"
        )

        # Non-tech country match via dynamic frontmatter
        assert (
            reconcile_location_strategy(
                "emea",
                ["Lyon, France"],
                "Senior Clinical Pharmacist\nLyon, France",
                ["emea", "france"],
                host_country="France",
                work_mode="onsite",
                wiki_dir=tmp_path,
            )
            == "france"
        )
        # Non-tech IC vs Executive routing via career_stream
        assert (
            reconcile_track_strategy(
                "medical-director",
                "Senior Clinical Pharmacist",
                ["clinical-specialist", "medical-director"],
                career_stream="professional_ic",
                career_level="senior",
                wiki_dir=tmp_path,
            )
            == "clinical-specialist"
        )
        assert (
            reconcile_track_strategy(
                "clinical-specialist",
                "Hospital Medical Director",
                ["clinical-specialist", "medical-director"],
                career_stream="executive",
                career_level="director_vp",
                wiki_dir=tmp_path,
            )
            == "medical-director"
        )
        # Non-tech wiki with zero track files gracefully returns ""
        assert reconcile_track_strategy("", "Finance Controller", [], career_stream="professional_ic") == ""
