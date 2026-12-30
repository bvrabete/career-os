import pytest
import argparse
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import MagicMock, patch

# Ensure src is in python path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from docx_generator import generate_docx
from generate_cv import _parse_synthesis_metadata, save_outputs
from generation.helpers import (
    _detect_employment_type,
    compress_experience_llm as _compress_experience_llm,
    generate_skill_bridging_map as _generate_skill_bridging_map,
    prune_recent_experience as _prune_recent_experience,
    score_by_keywords as _score_by_keywords,
)
from generation.nodes import node_analyzer, node_drafter
from generation.state import CVPipelineState
from schemas.cv_models import SkillBridgingOutput


class TestCVGeneratorPipeline:
    """Unit tests for the Career OS CV Generator Pipeline enhancements."""

    def test_score_by_keywords_exact_matches(self):
        """Test _score_by_keywords with exact whole-word matches."""
        text = "Experienced in Python and Azure Cloud deployments."
        keywords = ["Python", "Azure", "Cloud", "Nonexistent"]
        score = _score_by_keywords(text, keywords)
        assert score == 3

    def test_score_by_keywords_case_insensitivity(self):
        """Test _score_by_keywords is case-insensitive."""
        text = "experienced in python and azure cloud deployments."
        keywords = ["PYTHON", "AZURE", "CLOUD"]
        score = _score_by_keywords(text, keywords)
        assert score == 3

    def test_score_by_keywords_word_boundaries(self):
        """Test _score_by_keywords respects word boundaries (no partial matching)."""
        text = "We use Pythoneer and AzureDevOps daily."
        keywords = ["Python", "Azure"]
        score = _score_by_keywords(text, keywords)
        assert score == 0  # "Python" does not match "Pythoneer", "Azure" does not match "AzureDevOps"

    def test_score_by_keywords_empty_inputs(self):
        """Test _score_by_keywords handles empty inputs gracefully."""
        assert _score_by_keywords("", ["Python"]) == 0
        assert _score_by_keywords("Some text", []) == 0

    @patch("generation.helpers.get_model_for_step")
    def test_generate_skill_bridging_map_basic(self, mock_get_model):
        """Test _generate_skill_bridging_map returns expected dictionary."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        # Mock LLM returning valid JSON
        mock_response.content = '```json\n{"AWS": "Azure (equivalent)", "React": "Angular (equivalent)"}\n```'
        mock_llm.with_structured_output.return_value.invoke.return_value = SkillBridgingOutput(
            mappings={"AWS": "Azure (equivalent)", "React": "Angular (equivalent)"}
        )
        mock_get_model.return_value = mock_llm

        skills = ["Azure Cloud Platform", "Angular 17 Frontend"]
        keywords = ["AWS", "React"]

        bridge_map = _generate_skill_bridging_map(mock_llm, skills, keywords)

        assert bridge_map.get("AWS") == "Azure (equivalent)"
        assert bridge_map.get("React") == "Angular (equivalent)"

    @patch("generation.helpers.get_model_for_step")
    def test_generate_skill_bridging_map_invalid_json(self, mock_get_model):
        """Malformed structured mappings must not become an empty successful result."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Not a JSON string"
        mock_llm.invoke.return_value = mock_response
        mock_llm.with_structured_output.return_value.invoke.return_value = {"mappings": "invalid"}
        mock_get_model.return_value = mock_llm

        with pytest.raises(RuntimeError, match="Structured LLM invocation failed"):
            _generate_skill_bridging_map(mock_llm, [], ["AWS"])

    @patch("generation.nodes.node_requirement_extractor", return_value={"requirements": []})
    @patch("generation.analysis_nodes.get_step_config_summary", return_value={"step": "ANALYSIS", "provider": "openai", "model_name": "test", "reasoning_effort": None})
    @patch("generation.analysis_nodes.get_model_for_step")
    @patch("generation.nodes.get_wiki_dir")
    def test_node_analyzer_with_strategy_override(
        self, mock_get_wiki_dir, mock_get_model, _mock_meta, _mock_reqs
    ):
        """Test node_analyzer respects strategy_override."""
        mock_wiki_path = Path("/mock/wiki")
        mock_get_wiki_dir.return_value = mock_wiki_path

        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = json.dumps(
            {
                "stated": {
                    "posting_organization_type": "direct_employer",
                    "recruitment_agency_name": None,
                    "target_employer_name": "Mock Org",
                    "target_organization_slug": "mock-org",
                    "unnamed_employer_descriptor": None,
                    "target_role": "Mock Role",
                    "locations": ["Remote"],
                    "host_country": None,
                    "work_mode": "remote",
                    "employment_contract": "permanent",
                    "working_schedule": None,
                    "stated_responsibilities": [],
                },
                "inferred": {
                    "persona": "Staff Engineer",
                    "career_stream": "professional_ic",
                    "career_level": "lead_principal",
                    "leadership": {
                        "has_direct_reports": "not_stated",
                        "role_balance": "hands_on_tech_lead",
                        "people_management_signals": [],
                        "technical_leadership_signals": [],
                        "assessment_summary": "IC.",
                    },
                    "job_family": "Software Engineering",
                    "industry_domain": None,
                    "employer_archetype": "unspecified",
                    "keywords": ["Python", "K8s"],
                    "expectations": "Standard CV",
                    "interpretation_notes": [],
                },
            }
        )
        mock_llm.invoke.return_value = mock_response
        mock_get_model.return_value = mock_llm

        # Test state with strategy_override set to "ireland"
        state: CVPipelineState = {
            "job_description": "We need a Python coder",
            "iteration_count": 0,
            "strategy_override": "ireland",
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
            "projects_entries": [],
            "published_works_entries": [],
            "notes_entries": [],
            "few_shot_examples": [],
            "skill_bridging_map": {},
            "target_organization_slug": "",
            "target_role": "",
            "strategy_metadata": [],
            "languages_entries": [],
        }

        result = node_analyzer(state)

        # Verify region is the overridden value "ireland" instead of suggested "emea"
        assert result["target_region"] == "ireland"
        assert result["target_organization_slug"] == "mock-org"
        assert result["target_role"] == "Mock Role"

    @patch("generation.helpers.get_model_for_step")
    def test_compress_experience_llm_success(self, mock_get_model):
        """Test that _compress_experience_llm correctly calls retrieval model and compresses."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Compressed content summary."
        mock_llm.invoke.return_value = mock_response
        mock_get_model.return_value = mock_llm

        raw_experience = "---\ntype: experience\n---\nLong body list..."
        compressed = _compress_experience_llm(raw_experience)
        assert compressed == "Compressed content summary."
        mock_get_model.assert_called_once_with("RETRIEVAL")

    @patch("generation.drafter.get_model_for_step")
    def test_node_drafter_fallback_on_rate_limit(self, mock_get_model):
        """Test that node_drafter falls back to configured fallback model when OpenAI raises rate limit exception."""
        # Mock main LLM to raise RateLimitError
        mock_openai_llm = MagicMock()
        mock_openai_llm.invoke.side_effect = Exception("rate_limit_exceeded: TPM limit reached")
        mock_get_model.return_value = mock_openai_llm

        # Mock fallback LLM
        mock_gemini_llm = MagicMock()
        mock_gemini_response = MagicMock()
        from schemas.cv_models import StructuredCVDocument

        mock_gemini_response.content = StructuredCVDocument().model_dump_json()
        mock_gemini_llm.invoke.return_value = mock_gemini_response

        state: CVPipelineState = {
            "job_description": "We need a Python coder",
            "iteration_count": 0,
            "target_persona": "Persona",
            "target_region": "emea",
            "target_locations": [],
            "cv_expectations": "",
            "primary_keywords": [],
            "selected_entries": ["--- CAREER ENTRY: test.md ---\nContent"],
            "education_entries": [],
            "skills_entries": [],
            "strategy_info": "",
            "pdf_template": "",
            "draft_cv": "",
            "audit_feedback": "",
            "refiner_feedback": "",
            "projects_entries": [],
            "published_works_entries": [],
            "notes_entries": [],
            "few_shot_examples": [],
            "skill_bridging_map": {},
            "target_organization_slug": "org",
            "target_role": "role",
            "strategy_metadata": [],
            "strategy_override": "",
            "languages_entries": [],
        }

        with pytest.raises(RuntimeError, match="Drafting model invocation failed") as exc:
            node_drafter(state)
        assert "rate_limit_exceeded" in str(exc.value.__cause__)
        mock_openai_llm.invoke.assert_called_once()

    @patch("generation.drafter.get_model_for_step")
    def test_node_drafter_no_fallback_configured(self, mock_get_model):
        """Test that node_drafter raises the original exception when no fallback is configured."""
        # Mock main LLM to raise RateLimitError
        mock_openai_llm = MagicMock()
        mock_openai_llm.invoke.side_effect = RuntimeError("rate_limit_exceeded: TPM limit reached")
        mock_get_model.return_value = mock_openai_llm

        # Mock fallback loader to return None (no fallback configured)

        state: CVPipelineState = {
            "job_description": "We need a Python coder",
            "iteration_count": 0,
            "target_persona": "Persona",
            "target_region": "emea",
            "target_locations": [],
            "cv_expectations": "",
            "primary_keywords": [],
            "selected_entries": ["--- CAREER ENTRY: test.md ---\nContent"],
            "education_entries": [],
            "skills_entries": [],
            "strategy_info": "",
            "pdf_template": "",
            "draft_cv": "",
            "audit_feedback": "",
            "refiner_feedback": "",
            "projects_entries": [],
            "published_works_entries": [],
            "notes_entries": [],
            "few_shot_examples": [],
            "skill_bridging_map": {},
            "target_organization_slug": "org",
            "target_role": "role",
            "strategy_metadata": [],
            "strategy_override": "",
            "languages_entries": [],
        }

        with pytest.raises(RuntimeError) as context:
            node_drafter(state)
        assert "rate_limit_exceeded" in str(context.value.__cause__)

    def test_prune_recent_experience_top_achievements(self):
        """Test that _prune_recent_experience ranks and limits achievements to the top 4."""
        # Experience with 6 achievements
        test_content = """---
type: experience
title: "Senior Manager"
organization: [[test-org]]
dates:
  start: 2020-01-01
  end: Present
skills: [Python, Go]
---

# Senior Manager at Test Org

## Narrative & Reflections
This is some narrative text that should be stripped.

## Achievements

- **Situation**: Need a highly scalable microservice.
  - **Task**: Write a service in Python.
  - **Action**: Wrote it using FastAPI and asyncio.
  - **Result**: Handled 10k RPS.
- **Situation**: Legacy database migration.
  - **Task**: Migrate Postgres to CockroachDB.
  - **Action**: Automated with Python and SQL scripts.
  - **Result**: Zero downtime migration.
- **Situation**: Heavy manual deployment overhead.
  - **Task**: Reduce deploy time.
  - **Action**: Implemented Docker and Kubernetes CI/CD.
  - **Result**: Saved 20 hours a week.
- **Situation**: Team was not using Go.
  - **Task**: Standardize on Go for high performance.
  - **Action**: Trained 5 engineers in Go.
  - **Result**: Built new high speed RPC services.
- **Situation**: Low test coverage.
  - **Task**: Raise coverage to 90%.
  - **Action**: Wrote pytest unit tests.
  - **Result**: Fixed 15 bugs early.
- **Situation**: Unrelated achievement with low overlap.
  - **Task**: Paint the office kitchen.
  - **Action**: Painted it yellow.
  - **Result**: Better office mood.
"""

        # Run with keywords matching the first 4 achievements (Python, Postgres, Kubernetes, Go)
        pruned = _prune_recent_experience(test_content, ["Python", "Postgres", "Kubernetes", "Go"])

        # Verify that Narrative & Reflections is stripped
        assert "Narrative & Reflections" not in pruned
        assert "should be stripped" not in pruned

        # Verify that only 4 achievements are kept (and the "office kitchen" one is filtered out)
        assert "FastAPI" in pruned
        assert "CockroachDB" in pruned
        assert "Docker and Kubernetes" in pruned
        assert "Trained 5 engineers" in pruned
        assert "Paint the office kitchen" not in pruned

        # Count the number of achievements (Situation blocks)
        assert pruned.count("- **Situation") == 4

    def test_detect_employment_type_explicit(self):
        """Test _detect_employment_type with explicit frontmatter."""
        fm = {"employment_type": "Contract"}
        assert _detect_employment_type(fm, "") == "Contract"

        fm = {"employment_type": "Permanent"}
        assert _detect_employment_type(fm, "") == "Permanent"

        fm = {"employment_type": "contract"}
        assert _detect_employment_type(fm, "") == "Contract"

    def test_detect_employment_type_fallback(self):
        """Test _detect_employment_type fallbacks when frontmatter is missing."""
        fm = {"tags": ["contract", "remote"]}
        assert _detect_employment_type(fm, "") == "Contract"

        fm = {"title": "Contract Software Engineer"}
        assert _detect_employment_type(fm, "") == "Contract"

        fm = {}
        content = "Worked as a contractor for 6 months."
        assert _detect_employment_type(fm, content) == "Contract"

        fm = {}
        content = "Regular full-time software developer role."
        assert _detect_employment_type(fm, content) == "Permanent"


class TestDOCXGenerator:
    """Unit tests for the DOCX generation utility using Pandoc."""

    def test_docx_generation_success(self):
        """Test docx generation with valid input using tempfile."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "test_output.docx"
            md_content = "# Hello World\nSome body text."
            success = generate_docx(md_content, str(out_file))
            assert success
            assert out_file.exists()
            assert out_file.stat().st_size > 0

    @patch("docx.Document")
    def test_docx_generation_failure(self, mock_doc):
        """Test docx generation failure handling on document save or creation error."""
        # Mock docx.Document raising an exception
        mock_doc.side_effect = Exception("Mocked document creation failure")

        success = generate_docx("# Dummy", "dummy.docx")
        assert not success


class TestSynthesisFileReuse:
    """Unit tests for active synthesis file reuse logic."""

    def test_parse_synthesis_metadata(self):
        """Test parsing of status and created date from a synthesis file."""
        with tempfile.NamedTemporaryFile("w+", suffix=".md", delete=False, encoding="utf-8") as f:
            f.write("---\ntype: synthesis\nstatus: Generated\ncreated: 2026-07-01\n---\nDraft content")
            f_path = Path(f.name)
        try:
            meta = _parse_synthesis_metadata(f_path)
            assert meta.get("status") == "Generated"
            assert meta.get("created") == "2026-07-01"
        finally:
            f_path.unlink(missing_ok=True)


class TestOutputFolderHandling:
    """Unit tests for output folder handling logic."""

    def test_save_outputs_folder_append(self):
        """Test that save_outputs correctly appends the JD's name with .md if out is a folder."""

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "output_folder"
            args = argparse.Namespace(
                out=str(out_dir),
                jd="job-descriptions/my_jumbo_jd.txt",
                generate_pdf=False,
                generate_docx=False,
            )

            draft = "Draft content"
            final_state = {
                "evidence_validation": {"status": "role_bullet_provenance_passed"},
                "hr_review_critique": '{"pass": false, "rewrite_checklist": ["Improve positioning"]}',
            }
            synthesis_path = Path(tmp_dir) / "dossier" / "cv.md"
            synthesis_content = "synthesis"

            out_path = save_outputs(args, draft, final_state, synthesis_path, synthesis_content)

            expected_path = out_dir / "my_jumbo_jd.md"
            assert out_path == expected_path
            assert out_path.exists()
            with open(out_path, "r", encoding="utf-8") as f:
                assert f.read() == draft
            assert not (out_dir / "my_jumbo_jd_hr_review.md").exists()
            critique_path = synthesis_path.parent / "hr_review.md"
            assert critique_path.exists()
            assert "Improve positioning" in critique_path.read_text(encoding="utf-8")

    def test_save_outputs_blocks_without_role_bullet_validation(self, tmp_path: Path):
        args = argparse.Namespace(out=str(tmp_path / "cv.md"), jd="target.txt")
        with pytest.raises(ValueError, match="role-bullet provenance validation"):
            save_outputs(args, "Draft", {}, tmp_path / "synthesis.md", "Synthesis")
