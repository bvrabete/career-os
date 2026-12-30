"""Unit tests for Stage 1 schemas, node_job_analyzer, node_requirement_extractor, and traceability verification."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage
from pydantic import ValidationError
import pytest

from generate_cv import _resolve_synthesis_path
from generation.analysis_nodes import (
    _format_job_analysis_context,
    node_job_analyzer,
    node_requirement_extractor,
    verify_eligibility_traceability,
    verify_requirement_traceability,
)
from generation.state import CVPipelineState, EligibilityConstraint, JobRequirement
from schemas.analysis_models import (
    EligibilityConstraintMapping,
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
        "unnamed_employer_descriptor": None,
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
            "role_balance": "hands_on_tech_lead",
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
        "match_logic": "all",
        "alternatives": [],
        "caveat": None,
        "required_ownership": "hands-on production delivery",
        "importance_rationale": "Explicitly marked as Must have in Requirements.",
        "keywords": ["Python"],
        "source_text": "Must have: 5+ years of production Python backend engineering.",
        "additional_source_texts": [],
    }
    base.update(overrides)
    return base


def _valid_eligibility_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "elig-1",
        "constraint_type": "work_authorization",
        "text": "Existing legal right to work in Europe",
        "stated_requirement_level": "explicit_required",
        "source_section": "Additional Details",
        "employer_label_text": "Eligibility",
        "source_text": "Only candidates with an existing legal right to work in Europe will be considered.",
    }
    base.update(overrides)
    return base


class TestStage1StrictSchemas:
    """Verify zero plausible defaults, blank-string rejection, and explicit uncertainty support."""

    @pytest.mark.parametrize(
        "model_cls",
        [
            JobAnalysis,
            StatedJobFacts,
            LeadershipAssessment,
            InferredJobContext,
            RequirementMapping,
            EligibilityConstraintMapping,
        ],
    )
    def test_empty_payload_fails_validation(self, model_cls: type[Any]) -> None:
        with pytest.raises(ValidationError):
            model_cls.model_validate({})

    def test_blank_string_rejected_on_nullable_and_list_fields(self) -> None:
        with pytest.raises(ValidationError):
            JobAnalysis.model_validate(_valid_job_analysis_dict(stated={"target_employer_name": "   "}))
        with pytest.raises(ValidationError):
            JobAnalysis.model_validate(_valid_job_analysis_dict(stated={"unnamed_employer_descriptor": ""}))
        with pytest.raises(ValidationError):
            JobAnalysis.model_validate(_valid_job_analysis_dict(inferred={"job_family": ""}))
        with pytest.raises(ValidationError):
            RequirementMapping.model_validate(_valid_requirement_dict(source_section="  "))
        with pytest.raises(ValidationError):
            RequirementMapping.model_validate(_valid_requirement_dict(match_logic="any", alternatives=["retail", "  "]))
        with pytest.raises(ValidationError):
            RequirementMapping.model_validate(_valid_requirement_dict(caveat="  "))
        with pytest.raises(ValidationError):
            RequirementMapping.model_validate(_valid_requirement_dict(additional_source_texts=["   "]))

    def test_match_logic_and_alternatives_validator_enforces_boolean_consistency(self) -> None:
        with pytest.raises(ValidationError, match="match_logic='all'"):
            RequirementMapping.model_validate(
                _valid_requirement_dict(match_logic="all", alternatives=["cloud ops", "SRE"])
            )
        with pytest.raises(ValidationError, match="match_logic='any'"):
            RequirementMapping.model_validate(_valid_requirement_dict(match_logic="any", alternatives=[]))
        with pytest.raises(ValidationError, match="match_logic='mixed'"):
            RequirementMapping.model_validate(_valid_requirement_dict(match_logic="mixed", alternatives=[]))

        mixed_req = RequirementMapping.model_validate(
            _valid_requirement_dict(
                match_logic="mixed",
                alternatives=["cloud operations", "DevOps", "SRE"],
                caveat="Must also demonstrate SLA track record.",
                additional_source_texts=["Strong track record meeting SLAs."],
            )
        )
        assert mixed_req.match_logic == "mixed"
        assert mixed_req.caveat == "Must also demonstrate SLA track record."
        assert mixed_req.additional_source_texts == ["Strong track record meeting SLAs."]

    def test_explicit_unknown_inferred_yes_generic_and_alternatives_are_valid(self) -> None:
        sparse = _valid_job_analysis_dict(
            stated={
                "posting_organization_type": "generic_profile",
                "target_employer_name": None,
                "target_organization_slug": None,
                "unnamed_employer_descriptor": None,
                "host_country": None,
                "work_mode": "unspecified",
                "employment_contract": "unspecified",
                "working_schedule": None,
                "locations": [],
                "stated_responsibilities": [],
            },
            inferred={
                "career_stream": "people_management",
                "career_level": "manager",
                "leadership": {
                    "has_direct_reports": "inferred_yes",
                    "role_balance": "hands_on_manager",
                    "people_management_signals": ["Lead a team of 11 engineers"],
                    "technical_leadership_signals": ["Guide architecture reviews"],
                    "assessment_summary": "Hands-on engineering management with implied people management.",
                },
                "job_family": None,
                "industry_domain": None,
                "employer_archetype": "unspecified",
                "expectations": None,
            },
        )
        parsed = JobAnalysis.model_validate(sparse)
        assert parsed.stated.posting_organization_type == "generic_profile"
        assert parsed.inferred.leadership.has_direct_reports == "inferred_yes"
        assert parsed.inferred.leadership.role_balance == "hands_on_manager"

        req = RequirementMapping.model_validate(
            _valid_requirement_dict(
                stated_requirement_level="explicit_preferred",
                priority="supporting",
                weight=0.8,
                match_logic="any",
                alternatives=["retail", "supply chain", "knowledge graphs"],
            )
        )
        assert req.match_logic == "any"
        assert req.alternatives == ["retail", "supply chain", "knowledge graphs"]


class TestNodeJobAnalyzer:
    """Verify Stage 1 Step 1 pure JD analysis, agency/generic archive slugging, and metadata recording."""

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
        assert analysis.inferred.leadership.role_balance == "hands_on_tech_lead"
        assert result["target_organization_slug"] == "example-corp"
        assert result["archive_organization_slug"] == "example-corp"
        meta = result["stage1_run_metadata"]["job_analyzer"]
        assert meta["step"] == "ANALYSIS"
        assert meta["model_name"] == "test-model"
        assert len(meta["prompt_sha256"]) == 64

    def test_node_job_analyzer_agency_unnamed_client_keeps_stated_null_and_uses_agency_archive_slug(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = _valid_job_analysis_dict(
            stated={
                "posting_organization_type": "recruitment_agency",
                "recruitment_agency_name": "NorthStar Staffing",
                "target_employer_name": None,
                "target_organization_slug": "northstar-staffing",
                "unnamed_employer_descriptor": "an innovative manufacturer in Gelderland",
            }
        )
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content=JobAnalysis.model_validate(raw).model_dump_json())
        monkeypatch.setattr("generation.analysis_nodes.get_model_for_step", lambda step, **kw: mock_llm)
        monkeypatch.setattr(
            "generation.analysis_nodes.get_step_config_summary",
            lambda step: {"step": step, "provider": "openai", "model_name": "test-model", "reasoning_effort": None},
        )

        result = node_job_analyzer({"job_description": "NorthStar Staffing is hiring for an innovative manufacturer."})

        analysis = JobAnalysis.model_validate(result["job_analysis"])
        assert analysis.stated.target_employer_name is None
        assert analysis.stated.target_organization_slug is None
        assert analysis.stated.unnamed_employer_descriptor == "an innovative manufacturer in Gelderland"
        assert result["archive_organization_slug"] == "northstar-staffing"
        assert result["target_organization_slug"] == "northstar-staffing"

    def test_node_job_analyzer_generic_profile_uses_generic_archive_slug(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        raw = _valid_job_analysis_dict(
            stated={
                "posting_organization_type": "generic_profile",
                "recruitment_agency_name": None,
                "target_employer_name": None,
                "target_organization_slug": None,
                "target_role": "Principal Engineer",
            }
        )
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content=JobAnalysis.model_validate(raw).model_dump_json())
        monkeypatch.setattr("generation.analysis_nodes.get_model_for_step", lambda step, **kw: mock_llm)
        monkeypatch.setattr(
            "generation.analysis_nodes.get_step_config_summary",
            lambda step: {"step": step, "provider": "openai", "model_name": "test-model", "reasoning_effort": None},
        )
        monkeypatch.setattr("generate_cv.get_wiki_dir", lambda: tmp_path)

        result = node_job_analyzer({"job_description": "Generic target brief for Principal Engineer."})
        assert result["archive_organization_slug"] == "generic"
        assert result["job_analysis"]["stated"]["target_organization_slug"] is None

        syn_path, _created = _resolve_synthesis_path("generic", "principal-engineer", "2026-12-30", is_generic=True)
        assert syn_path == tmp_path / "wiki" / "synthesis" / "generic" / "2026-12-30-principal-engineer" / "cv.md"

    def test_node_job_analyzer_empty_jd_fails_fast(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            node_job_analyzer({"job_description": "   "})


class TestNodeRequirementExtractorAndTraceability:
    """Verify Stage 1 Step 2 strict handoff, separate eligibility constraints, and quote verification."""

    def test_node_requirement_extractor_requires_job_analysis(self) -> None:
        with pytest.raises(ValueError, match="job_analysis"):
            node_requirement_extractor({"job_description": "Some JD text"})

    def test_format_job_analysis_context_omits_paraphrased_stated_responsibilities(self) -> None:
        analysis = JobAnalysis.model_validate(_valid_job_analysis_dict())
        ctx = _format_job_analysis_context(analysis)
        assert "Stated Responsibilities" not in ctx
        assert "Lead platform architecture" not in ctx
        assert "role_balance=hands_on_tech_lead" in ctx

    def test_verify_requirement_and_eligibility_traceability(self) -> None:
        jd = (
            "Functie-eisen\n"
            "Vereist: Ervaring met het aansturen van meerdere teams.\n"
            "Pre: Kennis van cloud\nmodernisatie in retail.\n"
            "Additional Details\n"
            "Language Required: Fluent English.\n"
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
                match_logic="any",
                alternatives=["cloud modernization", "retail"],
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
            JobRequirement(
                id="req-4",
                text="Consolidated requirement with one unmatched extra quote",
                stated_requirement_level="explicit_required",
                source_section="Functie-eisen",
                employer_label_text="Vereist",
                priority="essential",
                weight=1.6,
                source_text="Vereist: Ervaring met het aansturen van meerdere teams.",
                additional_source_texts=["Invented second clause not in JD."],
            ),
        ]
        eligs = [
            EligibilityConstraint(
                id="elig-1",
                constraint_type="language",
                text="Fluent English required",
                stated_requirement_level="explicit_required",
                source_section="Additional Details",
                employer_label_text="Required",
                source_text="Language Required: Fluent English.",
            )
        ]

        warnings = verify_requirement_traceability(jd, reqs) + verify_eligibility_traceability(jd, eligs)

        assert reqs[0].source_quote_status == "exact_match"
        assert reqs[0].eligible_for_selection is True
        assert reqs[1].source_quote_status == "normalized_match"
        assert reqs[1].eligible_for_selection is True
        assert reqs[2].source_quote_status == "unmatched_quote"
        assert reqs[2].eligible_for_selection is False
        assert reqs[3].source_quote_status == "unmatched_quote"
        assert reqs[3].eligible_for_selection is False
        assert any("req-4" in w and "additional_source_texts[1]" in w for w in warnings)
        assert eligs[0].source_quote_status == "exact_match"
        assert eligs[0].source_section_verified is True
        assert eligs[0].employer_label_verified is True
        assert any("req-3" in w for w in warnings)

    def test_node_requirement_extractor_separates_eligibility_and_returns_zero_verified_without_raising(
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
            ],
            eligibility_constraints=[
                EligibilityConstraintMapping.model_validate(
                    _valid_eligibility_dict(
                        source_text="Only candidates with an existing legal right to work in Europe will be considered."
                    )
                )
            ],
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
            "job_description": (
                "Requirements\nMust have: Python and SQL.\nAdditional Details\n"
                "Eligibility: Only candidates with an existing legal right to work in Europe will be considered."
            ),
            "job_analysis": _valid_job_analysis_dict(),
            "stage1_run_metadata": {"job_analyzer": {"step": "ANALYSIS", "model_name": "analyze-model"}},
        }
        result = node_requirement_extractor(state)

        assert seen_steps == ["REQUIREMENT_EXTRACTION"]
        assert len(result["requirements"]) == 1
        assert result["requirements"][0]["eligible_for_selection"] is False
        assert len(result["eligibility_constraints"]) == 1
        assert result["eligibility_constraints"][0]["source_quote_status"] == "exact_match"
        assert len(result["excluded_unverified_requirements"]) == 1
        assert result["traceability_warnings"]
        assert result["stage1_run_metadata"]["requirement_extractor"]["step"] == "REQUIREMENT_EXTRACTION"
