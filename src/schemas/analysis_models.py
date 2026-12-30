"""Strict fail-fast Pydantic v2 schemas for Stage 1 JD analysis and requirement extraction."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

StatedRequirementLevel = Literal[
    "explicit_required",
    "explicit_preferred",
    "stated_unlabeled",
    "not_stated",
]
SourceQuoteStatus = Literal["exact_match", "normalized_match", "unmatched_quote"]
PostingOrganizationType = Literal[
    "direct_employer",
    "recruitment_agency",
    "confidential_employer",
    "generic_profile",
    "unknown",
]
DirectReportsStatus = Literal["explicit_yes", "inferred_yes", "explicit_no", "not_stated"]
RoleBalance = Literal[
    "hands_on_specialist",
    "hands_on_tech_lead",
    "hands_on_manager",
    "management_focused",
    "executive_strategic",
    "unspecified",
]
MatchLogic = Literal["all", "any", "mixed", "unspecified"]
EligibilityConstraintType = Literal[
    "work_authorization",
    "language",
    "location_work_mode",
    "contract_duration",
    "availability",
    "other",
]


def _reject_blank_optional_str(value: str | None) -> str | None:
    """Require explicit None rather than blank or whitespace-only strings for nullable fields."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        raise ValueError("Use null instead of an empty or whitespace-only string when unknown.")
    return stripped


def _require_non_blank_str(value: str) -> str:
    """Reject empty or whitespace-only values on required string fields."""
    stripped = value.strip()
    if not stripped:
        raise ValueError("Required string field must not be empty or whitespace-only.")
    return stripped


def _validate_non_blank_str_list(values: list[str]) -> list[str]:
    """Strip and reject empty or whitespace-only entries inside string lists."""
    cleaned: list[str] = []
    for item in values:
        stripped = item.strip()
        if not stripped:
            raise ValueError("List entries must not be empty or whitespace-only.")
        cleaned.append(stripped)
    return cleaned


class StatedJobFacts(BaseModel):
    """Facts explicitly stated in the Job Description (zero wiki or strategy coupling)."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    posting_organization_type: PostingOrganizationType
    recruitment_agency_name: str | None
    target_employer_name: str | None
    target_organization_slug: str | None
    unnamed_employer_descriptor: str | None
    target_role: str = Field(min_length=1)
    locations: list[str]
    host_country: str | None
    work_mode: Literal["onsite", "hybrid", "remote", "unspecified"]
    employment_contract: Literal[
        "permanent", "fixed_term", "contract_freelance", "part_time", "internship", "unspecified"
    ]
    working_schedule: str | None
    stated_responsibilities: list[str]

    @field_validator("target_role")
    @classmethod
    def _validate_target_role(cls, value: str) -> str:
        return _require_non_blank_str(value)

    @field_validator(
        "recruitment_agency_name",
        "target_employer_name",
        "target_organization_slug",
        "unnamed_employer_descriptor",
        "host_country",
        "working_schedule",
    )
    @classmethod
    def _validate_nullable_strings(cls, value: str | None) -> str | None:
        return _reject_blank_optional_str(value)


class LeadershipAssessment(BaseModel):
    """Explicit separation between technical/domain leadership, hands-on balance, and direct people management."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    has_direct_reports: DirectReportsStatus
    role_balance: RoleBalance
    people_management_signals: list[str]
    technical_leadership_signals: list[str]
    assessment_summary: str = Field(min_length=1)

    @field_validator("assessment_summary")
    @classmethod
    def _validate_summary(cls, value: str) -> str:
        return _require_non_blank_str(value)


class InferredJobContext(BaseModel):
    """Model interpretations derived from the JD; kept strictly distinct from stated facts."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    persona: str = Field(min_length=1)
    career_stream: Literal["professional_ic", "people_management", "executive", "operations_support", "unspecified"]
    career_level: Literal[
        "entry", "mid", "senior", "lead_principal", "manager", "director_vp", "c_level", "unspecified"
    ]
    leadership: LeadershipAssessment
    job_family: str | None
    industry_domain: str | None
    employer_archetype: Literal[
        "enterprise_corporate",
        "intrapreneurial_bu",
        "scaleup_growth",
        "early_stage_startup",
        "public_sector_nonprofit",
        "consulting_agency",
        "smb",
        "unspecified",
    ]
    keywords: list[str] = Field(min_length=1)
    expectations: str | None
    interpretation_notes: list[str]

    @field_validator("persona")
    @classmethod
    def _validate_persona(cls, value: str) -> str:
        return _require_non_blank_str(value)

    @field_validator("job_family", "industry_domain", "expectations")
    @classmethod
    def _validate_nullable_inferred(cls, value: str | None) -> str | None:
        return _reject_blank_optional_str(value)


class JobAnalysis(BaseModel):
    """Stage 1 Step 1 output: pure JD analysis separating stated facts from interpretations."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    stated: StatedJobFacts
    inferred: InferredJobContext


class RequirementMapping(BaseModel):
    """One strict, traceable career-evidence requirement extracted from a job description."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    category: Literal[
        "core_technical",
        "system_architecture",
        "leadership_management",
        "domain_specialization",
        "delivery_methodology",
        "business_impact",
        "cultural_soft_skill",
    ]
    stated_requirement_level: StatedRequirementLevel
    source_section: str | None
    employer_label_text: str | None
    priority: Literal["essential", "important", "supporting"]
    weight: float = Field(ge=0.1, le=2.0)
    match_logic: MatchLogic
    alternatives: list[str]
    caveat: str | None
    required_ownership: str | None
    importance_rationale: str = Field(min_length=1)
    keywords: list[str]
    source_text: str = Field(min_length=1)
    additional_source_texts: list[str]

    @field_validator("id", "text", "importance_rationale", "source_text")
    @classmethod
    def _validate_required_strings(cls, value: str) -> str:
        return _require_non_blank_str(value)

    @field_validator("source_section", "employer_label_text", "caveat", "required_ownership")
    @classmethod
    def _validate_nullable_fields(cls, value: str | None) -> str | None:
        return _reject_blank_optional_str(value)

    @field_validator("alternatives", "additional_source_texts")
    @classmethod
    def _validate_string_lists(cls, values: list[str]) -> list[str]:
        return _validate_non_blank_str_list(values)

    @model_validator(mode="after")
    def _validate_match_logic_and_alternatives(self) -> "RequirementMapping":
        if self.match_logic == "all" and self.alternatives:
            raise ValueError(
                "match_logic='all' requires an empty alternatives list; use 'any' or 'mixed' when alternatives exist."
            )
        if self.match_logic in {"any", "mixed"} and not self.alternatives:
            raise ValueError(f"match_logic={self.match_logic!r} requires at least one entry in alternatives.")
        return self


class EligibilityConstraintMapping(BaseModel):
    """One strict, traceable eligibility or engagement logistics gate extracted separately from career requirements."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    id: str = Field(min_length=1)
    constraint_type: EligibilityConstraintType
    text: str = Field(min_length=1)
    stated_requirement_level: StatedRequirementLevel
    source_section: str | None
    employer_label_text: str | None
    source_text: str = Field(min_length=1)

    @field_validator("id", "text", "source_text")
    @classmethod
    def _validate_required_strings(cls, value: str) -> str:
        return _require_non_blank_str(value)

    @field_validator("source_section", "employer_label_text")
    @classmethod
    def _validate_nullable_fields(cls, value: str | None) -> str | None:
        return _reject_blank_optional_str(value)


class EligibilityConstraint(BaseModel):
    """Verified eligibility or engagement logistics item tracked outside Stage 2 career-achievement scoring."""

    id: str
    constraint_type: EligibilityConstraintType = "other"
    text: str
    stated_requirement_level: StatedRequirementLevel = "stated_unlabeled"
    source_section: str | None = None
    employer_label_text: str | None = None
    source_text: str = ""
    source_quote_verified: bool = True
    source_quote_status: SourceQuoteStatus = "exact_match"
    source_section_verified: bool | None = None
    employer_label_verified: bool | None = None


class RequirementMapperOutput(BaseModel):
    """Structured LLM output for Stage 1 Step 2 JD requirement and eligibility extraction."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    requirements: list[RequirementMapping] = Field(min_length=1)
    eligibility_constraints: list[EligibilityConstraintMapping]
