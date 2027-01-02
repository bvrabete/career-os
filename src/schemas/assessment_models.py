"""Strict Pydantic v2 input, output, and feasibility schemas for Stage 2A single-role evidence assessment."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from schemas.wiki_input_models import CaseStudyContextCard

PassageSourceKind = Literal[
    "role_context",
    "role_achievement",
    "linked_context_card",
    "linked_overview",
    "linked_candidate_contributions",
    "linked_impact",
    "linked_team_limitations",
    "linked_architecture",
    "linked_other",
]
LinkedAssetKind = Literal["case_study", "project", "patent", "publication"]
AllAssetKind = Literal["experience", "case_study", "project", "patent", "publication"]
InspectionDepth = Literal["full_text", "context_card_only"]
EvidenceRole = Literal["candidate_action", "contextual_evidence"]
AttributionStatus = Literal[
    "candidate_personal",
    "shared_or_team",
    "partner_or_external",
    "unknown",
    "not_applicable",
]
PassageSupportType = Literal["direct", "partial", "transferable", "contextual", "uncertain"]
OverallMatchType = Literal["direct", "partial", "transferable", "unsupported", "uncertain"]
RoleMembership = Literal["current_role", "other_role", "cross_tenure_shared", "unknown"]
ClauseCoverageStatus = Literal["established", "partial", "transferable", "not_established", "uncertain"]


class AssessmentSourcePassage(BaseModel):
    """Single traceable passage indexed by exact byte/line coordinates into the saved source snapshot."""

    model_config = ConfigDict(extra="forbid")

    passage_id: str = Field(min_length=1)
    bundle_role_slug: str = Field(min_length=1)
    source_role_slugs: list[str]
    passage_role_slugs: list[str]
    role_membership: RoleMembership
    source_dates_display: str | None
    snapshot_rel_path: str = Field(min_length=1)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    source_ref: str = Field(min_length=1)
    section_path: list[str] = Field(min_length=1)
    source_kind: PassageSourceKind
    asset_kind: AllAssetKind
    asset_slug: str = Field(min_length=1)
    asset_delivery_status: str | None
    asset_status_notes: str | None
    asset_candidate_attribution: str | None
    asset_attribution_notes: str | None
    passage_delivery_status: str | None
    passage_attribution: str | None
    parsed_context_card: CaseStudyContextCard | None = None
    source_files: list[str]
    verbatim_text: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_spans(self) -> "AssessmentSourcePassage":
        if self.end_line < self.start_line:
            raise ValueError(f"end_line ({self.end_line}) cannot precede start_line ({self.start_line}).")
        if self.end_char <= self.start_char:
            raise ValueError(f"end_char ({self.end_char}) must exceed start_char ({self.start_char}).")
        return self


class LinkedAssetSource(BaseModel):
    """Validated linked career asset included inside a single-role Stage 2A assessment bundle."""

    model_config = ConfigDict(extra="forbid")

    asset_kind: LinkedAssetKind
    slug: str = Field(min_length=1)
    title: str = Field(min_length=1)
    source_ref: str = Field(min_length=1)
    snapshot_rel_path: str = Field(min_length=1)
    file_sha256: str = Field(min_length=64, max_length=64)
    dates_display: str | None
    related_experiences: list[str]
    delivery_status: str | None
    status_notes: str | None
    candidate_attribution: str | None
    attribution_notes: str | None
    inspection_depth: InspectionDepth
    sources: list[str]
    passages: list[AssessmentSourcePassage]


class RoleAssessmentInputBundle(BaseModel):
    """Complete, lossless Stage 2A input bundle for assessing one validated career role."""

    model_config = ConfigDict(extra="forbid")

    role_slug: str = Field(min_length=1)
    role_title: str = Field(min_length=1)
    organization: str = Field(min_length=1)
    location: str | None
    dates_display: str | None
    start_date: str | None
    end_date: str | None
    employment_type: str = Field(min_length=1)
    scope: dict[str, Any]
    skills: list[str]
    role_source_ref: str = Field(min_length=1)
    role_snapshot_rel_path: str = Field(min_length=1)
    role_file_sha256: str = Field(min_length=64, max_length=64)
    role_sources: list[str]
    context_passages: list[AssessmentSourcePassage]
    achievement_passages: list[AssessmentSourcePassage]
    linked_assets: list[LinkedAssetSource]
    excluded_narrative_sections: list[str]
    total_passages: int = Field(ge=0)
    total_chars: int = Field(ge=0)
    estimated_tokens: int = Field(ge=0)
    source_char_breakdown: dict[str, int]

    def all_passages(self) -> list[AssessmentSourcePassage]:
        """Return every passage in deterministic order across context, achievements, and linked assets."""
        items: list[AssessmentSourcePassage] = [*self.context_passages, *self.achievement_passages]
        for asset in self.linked_assets:
            items.extend(asset.passages)
        return items

    def all_passages_by_id(self) -> dict[str, AssessmentSourcePassage]:
        """Return passage_id -> AssessmentSourcePassage lookup table for validation and rendering."""
        return {passage.passage_id: passage for passage in self.all_passages()}


class RequirementClauseCoverage(BaseModel):
    """Coverage assessment for one identifiable clause or component of a job requirement."""

    model_config = ConfigDict(extra="forbid")

    clause: str = Field(min_length=1)
    required_for_direct: bool
    status: ClauseCoverageStatus
    notes: str | None

    @model_validator(mode="after")
    def _validate_clause(self) -> "RequirementClauseCoverage":
        if not self.clause.strip():
            raise ValueError("clause must be non-empty.")
        return self


class EvidenceAssessmentLink(BaseModel):
    """Single passage-level assessment link cited for a requirement."""

    model_config = ConfigDict(extra="forbid")

    passage_id: str = Field(min_length=1)
    source_ref: str = Field(min_length=1)
    quoted_excerpt: str = Field(min_length=1)
    evidence_role: EvidenceRole
    attribution_status: AttributionStatus
    passage_support_type: PassageSupportType
    matched_alternatives: list[str]
    candidate_contribution: str | None
    supported_scope: str = Field(min_length=1)
    attribution_or_status_notes: str | None

    @model_validator(mode="after")
    def _validate_attribution_invariants(self) -> "EvidenceAssessmentLink":
        if not self.quoted_excerpt.strip():
            raise ValueError("quoted_excerpt must be non-empty.")
        if not self.supported_scope.strip():
            raise ValueError("supported_scope must be non-empty.")
        if self.evidence_role == "candidate_action" and self.attribution_status not in (
            "candidate_personal",
            "shared_or_team",
        ):
            raise ValueError(
                "evidence_role='candidate_action' requires attribution_status in "
                "('candidate_personal', 'shared_or_team')."
            )
        contrib = (self.candidate_contribution or "").strip()
        notes = (self.attribution_or_status_notes or "").strip()
        if self.evidence_role == "candidate_action":
            if self.attribution_status == "candidate_personal" and not contrib:
                raise ValueError("attribution_status='candidate_personal' requires non-empty candidate_contribution.")
            if self.attribution_status == "shared_or_team" and not contrib and not notes:
                raise ValueError(
                    "attribution_status='shared_or_team' with candidate_contribution=None requires "
                    "non-empty attribution_or_status_notes explaining why individual action is unspecified."
                )
        if self.attribution_status in ("partner_or_external", "unknown", "not_applicable") and (
            self.candidate_contribution is not None
        ):
            raise ValueError(
                f"attribution_status='{self.attribution_status}' requires candidate_contribution=None."
            )
        return self


class RoleRequirementAssessment(BaseModel):
    """Overall Stage 2A assessment of one Step 1B requirement against one validated role bundle."""

    model_config = ConfigDict(extra="forbid")

    requirement_id: str = Field(min_length=1)
    clause_assessments: list[RequirementClauseCoverage] = Field(min_length=1)
    overall_match_type: OverallMatchType
    matched_alternatives: list[str]
    supporting_evidence: list[EvidenceAssessmentLink]
    context_evidence: list[EvidenceAssessmentLink]
    assessment_summary: str = Field(min_length=1)
    not_established_in_inspected_material: str | None
    status_or_attribution_caveats: str | None
    recommended_drilldown_assets: list[str]

    def _validate_evidence_partition(self) -> None:
        for link in self.supporting_evidence:
            if link.evidence_role != "candidate_action" or link.passage_support_type == "contextual":
                raise ValueError(
                    "supporting_evidence links must have evidence_role='candidate_action' "
                    "and passage_support_type != 'contextual' (place contextual passages in context_evidence)."
                )
        for link in self.context_evidence:
            if link.evidence_role != "contextual_evidence" or link.passage_support_type != "contextual":
                raise ValueError(
                    "context_evidence links must have evidence_role='contextual_evidence' "
                    "and passage_support_type='contextual'."
                )
            if link.matched_alternatives:
                raise ValueError("context_evidence links must have matched_alternatives=[].")

    def _validate_clause_consistency(self) -> None:
        if self.overall_match_type == "unsupported":
            for clause in self.clause_assessments:
                if clause.status in ("established", "transferable"):
                    raise ValueError(
                        f"overall_match_type='unsupported' cannot contain clause '{clause.clause}' "
                        f"with status='{clause.status}'."
                    )
            return
        if self.overall_match_type != "direct":
            return
        for clause in self.clause_assessments:
            if clause.required_for_direct and clause.status != "established":
                raise ValueError(
                    f"overall_match_type='direct' cannot have required clause '{clause.clause}' "
                    f"with status='{clause.status}'."
                )
        if not any(clause.status == "established" for clause in self.clause_assessments):
            raise ValueError("overall_match_type='direct' requires at least one clause with status='established'.")

    @model_validator(mode="after")
    def _validate_match_invariants(self) -> "RoleRequirementAssessment":
        if not self.assessment_summary.strip():
            raise ValueError("assessment_summary must be non-empty.")
        self._validate_evidence_partition()
        if self.overall_match_type == "unsupported":
            if self.supporting_evidence:
                raise ValueError("overall_match_type='unsupported' requires supporting_evidence=[].")
            if self.matched_alternatives:
                raise ValueError("overall_match_type='unsupported' requires matched_alternatives=[].")
        elif self.overall_match_type in ("direct", "partial", "transferable") and not self.supporting_evidence:
            raise ValueError(
                f"overall_match_type='{self.overall_match_type}' requires at least one supporting_evidence link."
            )
        self._validate_clause_consistency()
        return self


class LLMEvidenceAssessmentLink(BaseModel):
    """LLM wire schema for one cited passage (cites passage_id + quoted_excerpt; source_ref is hydrated)."""

    model_config = ConfigDict(extra="forbid")

    passage_id: str = Field(min_length=1)
    quoted_excerpt: str = Field(min_length=1)
    evidence_role: EvidenceRole
    attribution_status: AttributionStatus
    passage_support_type: PassageSupportType
    matched_alternatives: list[str]
    candidate_contribution: str | None
    supported_scope: str = Field(min_length=1)
    attribution_or_status_notes: str | None


class LLMRoleRequirementAssessment(BaseModel):
    """LLM wire schema for one requirement assessment before deterministic source_ref hydration."""

    model_config = ConfigDict(extra="forbid")

    requirement_id: str = Field(min_length=1)
    clause_assessments: list[RequirementClauseCoverage] = Field(min_length=1)
    overall_match_type: OverallMatchType
    matched_alternatives: list[str]
    supporting_evidence: list[LLMEvidenceAssessmentLink]
    context_evidence: list[LLMEvidenceAssessmentLink]
    assessment_summary: str = Field(min_length=1)
    not_established_in_inspected_material: str | None
    status_or_attribution_caveats: str | None
    recommended_drilldown_assets: list[str]


class LLMRoleAssessmentOutput(BaseModel):
    """LLM wire schema for Stage 2A output (avoids redundant LLM re-typing of file:line source_ref strings)."""

    model_config = ConfigDict(extra="forbid")

    role_slug: str = Field(min_length=1)
    requirement_assessments: list[LLMRoleRequirementAssessment] = Field(min_length=1)
    bundle_context_notes: list[str]


class RoleAssessmentOutput(BaseModel):
    """Structured Stage 2A model output assessing one validated role against all verified Step 1B requirements."""

    model_config = ConfigDict(extra="forbid")

    role_slug: str = Field(min_length=1)
    requirement_assessments: list[RoleRequirementAssessment] = Field(min_length=1)
    bundle_context_notes: list[str]


class Stage2FailedFeasibilityRecord(BaseModel):
    """Structured failure telemetry persisted on context-limit or model/validation failures."""

    model_config = ConfigDict(extra="forbid")

    failure_kind: Literal["context_limit", "model_or_validation_error"]
    role_slug: str = Field(min_length=1)
    step_config: dict[str, Any]
    total_passages: int = Field(ge=0)
    total_chars: int = Field(ge=0)
    estimated_tokens: int = Field(ge=0)
    source_char_breakdown: dict[str, int]
    error_type: str = Field(min_length=1)
    error_message: str = Field(min_length=1)
    timestamp_utc: str = Field(min_length=1)
