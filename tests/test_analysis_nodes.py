"""Unit tests for Stage 1 schemas, node_job_analyzer, node_requirement_extractor, and traceability verification."""

from typing import Any
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage
from pydantic import ValidationError
import pytest

from generation.analysis_nodes import (
    node_job_analyzer,
    node_requirement_extractor,
    verify_requirement_traceability,
)
from generation.state import CVPipelineState, JobRequirement
from schemas.analysis_models import (
    InferredJobContext,
    JobAnalysis,
    LeadershipAssessment,
    RequirementMapperOutput,
    RequirementMapping,
    StatedJobFacts,
)


def _valid_job_analysis_dict(**overrides: Any) -> dict[str, Any]:
    stated: dict[str, Any] = {
        "posting_organization_type": "direct_employer",
        "recruitment_agency_name": None,
        "target_employer_name": "Example Corp",
        "target_organization_slug": "example-corp",
        "target_role": "Lead Systems Engineer",
        "locations": ["Amsterdam"],
        "host_country": "Netherlands",
        "work_mode": "hybrid",
        "employment_contract": "permanent",
        "working_schedule": "3 days onsite",
        "stated_responsibilities": ["Lead platform architecture", "Mentor senior engineers"],
    }
    inferred: dict[str, Any] = {
        "persona": "Hands-on technical leader owning distributed platform architecture.",
        "career_stream": "professional_ic",
        "career_level": "lead_principal",
        "leadership": {
            "has_direct_reports": "explicit_no",
            "people_management_signals": [],
            "technical_leadership_signals": ["Lead platform architecture", "Mentor senior engineers"],
            "assessment_summary": "Technical leadership without direct people management.",
        },
        "job_family": "Software Engineering",
        "industry_domain": "Enterprise Software",
        "employer_archetype": "scaleup_growth",
        "keywords": ["Python", "Distributed Systems"],
        "expectations": "Concise metric-backed technical CV",
        "interpretation_notes": ["Role emphasizes architecture and peer mentoring over hiring."],
    }
    if "stated" in overrides:
        stated.update(overrides["stated"])
    if "inferred" in overrides:
        inferred.update(overrides["inferred"])
    return {"stated": stated, "inferred": inferred}


def _valid_requirement_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "req-1",
        "text": "Production Python backend engineering",
        "category": "core_technical",
        "stated_requirement_level": "explicit_required",
        "source_section": "Requirements",
        "employer_label_text": "Must have",
        "priority": "essential",
        "weight": 1.8,
        "required_ownership": "hands-on production delivery",
        "importance_rationale": "Explicitly marked as Must have in Requirements.",
        "keywords": ["Python"],
        "source_text": "Must have: 5+ years of production Python backend engineering.",
    }
    base.update(overrides)
    return base


class TestStage1StrictSchemas:
    """Verify zero plausible defaults, blank-string rejection, and explicit uncertainty support."""

    @pytest.mark.parametrize(
        "model_cls",
        [JobAnalysis, StatedJobFacts, LeadershipAssessment, InferredJobContext, RequirementMapping],
    )
    def test_empty_payload_fails_validation(self, model_cls: type[Any]) -> None:
        with pytest.raises(ValidationError):
            model_cls.model_validate({})

    def test_blank_string_rejected_on_nullable_fields(self) -> None:
        bad_analysis = _valid_job_analysis_dict(stated={"target_employer_name": "   "})
        with pytest.raises(ValidationError):
            JobAnalysis.model_validate(bad_analysis)

        bad_inferred = _valid_job_analysis_dict(inferred={"job_family": ""})
        with pytest.raises(ValidationError):
            JobAnalysis.model_validate(bad_inferred)

        bad_req = _valid_requirement_dict(source_section="  ")
        with pytest.raises(ValidationError):
            RequirementMapping.model_validate(bad_req)

    def test_explicit_unknown_and_null_values_are_valid(self) -> None:
        sparse = _valid_job_analysis_dict(
            stated={
                "posting_organization_type": "unknown",
                "target_employer_name": None,
                "target_organization_slug": None,
                "host_country": None,
                "work_mode": "unspecified",
                "employment_contract": "unspecified",
                "working_schedule": None,
                "locations": [],
                "stated_responsibilities": [],
            },
            inferred={
                "career_stream": "unspecified",
                "career_level": "unspecified",
                "leadership": {
                    "has_direct_reports": "not_stated",
                    "people_management_signals": [],
                    "technical_leadership_signals": [],
                    "assessment_summary": "Posting is too sparse to establish leadership scope.",
                },
                "job_family": None,
                "industry_domain": None,
                "employer_archetype": "unspecified",
                "expectations": None,
            },
        )
        parsed = JobAnalysis.model_validate(sparse)
        assert parsed.stated.posting_organization_type == "unknown"
        assert parsed.stated.target_employer_name is None
        assert parsed.inferred.career_stream == "unspecified"
        assert parsed.inferred.job_family is None


class TestNodeJobAnalyzer:
    """Verify Stage 1 Step 1 pure JD analysis, agency guard, and metadata recording."""

    def test_node_job_analyzer_separates_stated_inferred_and_records_metadata(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        payload = JobAnalysis.model_validate(_valid_job_analysis_dict()).model_dump_json()
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content=payload)
        monkeypatch.setattr("generation.analysis_nodes.get_model_for_step", lambda step, **kw: mock_llm)
        monkeypatch.setattr(
            "generation.analysis_nodes.get_step_config_summary",
            lambda step: {"step": step, "provider": "openai", "model_name": "test-model", "reasoning_effort": "low"},
        )

        result = node_job_analyzer({"job_description": "Lead Systems Engineer in Amsterdam."})

        analysis = JobAnalysis.model_validate(result["job_analysis"])
        assert analysis.stated.target_role == "Lead Systems Engineer"
        assert analysis.inferred.leadership.has_direct_reports == "explicit_no"
        assert result["target_role"] == "Lead Systems Engineer"
        assert result["target_organization_slug"] == "example-corp"
        meta = result["stage1_run_metadata"]["job_analyzer"]
        assert meta["step"] == "ANALYSIS"
        assert meta["model_name"] == "test-model"
        assert meta["prompt_file"] == "analyzer.txt"
        assert len(meta["prompt_sha256"]) == 64

    def test_node_job_analyzer_agency_guard_does_not_fabricate_employer_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = _valid_job_analysis_dict(
            stated={
                "posting_organization_type": "recruitment_agency",
                "recruitment_agency_name": "NorthStar Staffing",
                "target_employer_name": None,
                "target_organization_slug": "northstar-staffing",
            }
        )
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content=JobAnalysis.model_validate(raw).model_dump_json())
        monkeypatch.setattr("generation.analysis_nodes.get_model_for_step", lambda step, **kw: mock_llm)
        monkeypatch.setattr(
            "generation.analysis_nodes.get_step_config_summary",
            lambda step: {"step": step, "provider": "openai", "model_name": "test-model", "reasoning_effort": None},
        )

        result = node_job_analyzer({"job_description": "NorthStar Staffing is hiring for an unnamed client."})

        analysis = JobAnalysis.model_validate(result["job_analysis"])
        assert analysis.stated.target_employer_name is None
        assert analysis.stated.target_organization_slug == "confidential-employer"
        assert result["target_organization_slug"] == "confidential-employer"

    def test_node_job_analyzer_empty_jd_fails_fast(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            node_job_analyzer({"job_description": "   "})


class TestNodeRequirementExtractorAndTraceability:
    """Verify Stage 1 Step 2 strict handoff, single-owner presence verifier, and 0-verified inspection."""

    def test_node_requirement_extractor_requires_job_analysis(self) -> None:
        with pytest.raises(ValueError, match="job_analysis"):
            node_requirement_extractor({"job_description": "Some JD text"})

    def test_verify_requirement_traceability_handles_exact_normalized_unmatched_and_non_english(self) -> None:
        jd = (
            "Functie-eisen\n"
            "Vereist: Ervaring met het aansturen van meerdere teams.\n"
            "Pre: Kennis van cloud\nmodernisatie in retail.\n"
        )
        reqs = [
            JobRequirement(
                id="req-1",
                text="Multi-team people leadership",
                stated_requirement_level="explicit_required",
                source_section="Functie-eisen",
                employer_label_text="Vereist",
                priority="essential",
                weight=1.8,
                source_text="Vereist: Ervaring met het aansturen van meerdere teams.",
            ),
            JobRequirement(
                id="req-2",
                text="Cloud modernization in retail",
                stated_requirement_level="explicit_preferred",
                source_section="Functie-eisen",
                employer_label_text="Pre",
                priority="supporting",
                weight=0.8,
                source_text="Pre: Kennis van cloud modernisatie in retail.",
            ),
            JobRequirement(
                id="req-3",
                text="Fabricated requirement",
                stated_requirement_level="stated_unlabeled",
                source_section="Nonexistent Heading",
                employer_label_text="Mandatory",
                priority="important",
                weight=1.2,
                source_text="This quote does not appear in the job description.",
            ),
        ]

        warnings = verify_requirement_traceability(jd, reqs)

        assert reqs[0].source_quote_status == "exact_match"
        assert reqs[0].source_quote_verified is True
        assert reqs[0].source_section_verified is True
        assert reqs[0].employer_label_verified is True
        assert reqs[0].eligible_for_selection is True

        assert reqs[1].source_quote_status == "normalized_match"
        assert reqs[1].source_quote_verified is True
        assert reqs[1].eligible_for_selection is True

        assert reqs[2].source_quote_status == "unmatched_quote"
        assert reqs[2].source_quote_verified is False
        assert reqs[2].source_section_verified is False
        assert reqs[2].employer_label_verified is False
        assert reqs[2].eligible_for_selection is False
        assert any("req-3" in w for w in warnings)

    def test_node_requirement_extractor_returns_zero_verified_without_raising_and_preserves_metadata(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        extracted = RequirementMapperOutput(
            requirements=[
                RequirementMapping.model_validate(
                    _valid_requirement_dict(
                        id="req-unmatched",
                        source_text="Paraphrased text absent from the original JD.",
                    )
                )
            ]
        )
        seen_steps: list[str] = []

        def _fake_get_model(step: str, **kwargs: Any) -> MagicMock:
            _ = kwargs
            seen_steps.append(step)
            return MagicMock()

        monkeypatch.setattr("generation.analysis_nodes.get_model_for_step", _fake_get_model)
        monkeypatch.setattr("generation.analysis_nodes.invoke_structured_llm", lambda llm, schema, msgs: extracted)
        monkeypatch.setattr(
            "generation.analysis_nodes.get_step_config_summary",
            lambda step: {"step": step, "provider": "openai", "model_name": "extract-model", "reasoning_effort": "low"},
        )

        state: CVPipelineState = {
            "job_description": "Requirements\nMust have: Python and SQL.",
            "job_analysis": _valid_job_analysis_dict(),
            "stage1_run_metadata": {"job_analyzer": {"step": "ANALYSIS", "model_name": "analyze-model"}},
        }
        result = node_requirement_extractor(state)

        assert seen_steps == ["REQUIREMENT_EXTRACTION"]
        assert len(result["requirements"]) == 1
        assert result["requirements"][0]["eligible_for_selection"] is False
        assert len(result["excluded_unverified_requirements"]) == 1
        assert result["traceability_warnings"]
        assert result["stage1_run_metadata"]["job_analyzer"]["model_name"] == "analyze-model"
        assert result["stage1_run_metadata"]["requirement_extractor"]["step"] == "REQUIREMENT_EXTRACTION"
        assert result["stage1_run_metadata"]["requirement_extractor"]["model_name"] == "extract-model"
