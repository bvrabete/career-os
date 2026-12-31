"""Strict fail-fast Pydantic v2 schemas for Stage 1 Step 3 (Strategy Selection)."""

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

StrategyResolutionStatus = Literal["resolved", "needs_selection"]
CandidateMatchKind = Literal["matched_candidate", "available_option"]
ConcurrentRolePolicy = Literal["primary_focus", "highlight_ventures"]
PageLimitMode = Literal["preferred", "hard"]
TimelinePolicyStatus = Literal["dates_preserved_selection_deferred"]
DirectiveOrigin = Literal[
    "declared_frontmatter",
    "legacy_parser_default",
    "cli_override",
    "startup_employer_override",
]


def _require_non_blank(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("Required string field must not be empty or whitespace-only.")
    return stripped


def _reject_blank_optional(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        raise ValueError("Use null instead of an empty or whitespace-only string.")
    return stripped


class StrategyCandidate(BaseModel):
    """One matched candidate (with fit_reason) or unmatched manual option (fit_reason=None)."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    slug: str = Field(min_length=1)
    match_kind: CandidateMatchKind
    rule_id: str | None
    fit_reason: str | None

    @field_validator("slug")
    @classmethod
    def _validate_slug(cls, value: str) -> str:
        return _require_non_blank(value)

    @field_validator("rule_id", "fit_reason")
    @classmethod
    def _validate_optional_fields(cls, value: str | None) -> str | None:
        return _reject_blank_optional(value)

    @model_validator(mode="after")
    def _validate_match_kind_contract(self) -> "StrategyCandidate":
        if self.match_kind == "matched_candidate":
            if self.fit_reason is None or self.rule_id is None:
                raise ValueError("matched_candidate entries require non-empty rule_id and fit_reason.")
        elif self.fit_reason is not None or self.rule_id is not None:
            raise ValueError("available_option entries must have rule_id=None and fit_reason=None.")
        return self


class PositioningBrief(BaseModel):
    """Structured hybrid-role positioning guidance without injecting conflicting track prose."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    primary_track: str = Field(min_length=1)
    secondary_track: str | None = None
    role_balance: str = Field(min_length=1)
    primary_emphasis: str = Field(min_length=1)
    secondary_emphasis: str | None = None
    scale_context: str = Field(min_length=1)
    remit_notes: list[str] = Field(default_factory=list)
    job_core_priorities: list[str] = Field(default_factory=list)
    job_preferred_differentiators: list[str] = Field(default_factory=list)
    eligibility_gates: list[str] = Field(default_factory=list)

    @field_validator("primary_track", "role_balance", "primary_emphasis", "scale_context")
    @classmethod
    def _validate_required_brief_strings(cls, value: str) -> str:
        return _require_non_blank(value)

    @field_validator("secondary_track", "secondary_emphasis")
    @classmethod
    def _validate_optional_brief_strings(cls, value: str | None) -> str | None:
        return _reject_blank_optional(value)


class StrategyDirectives(BaseModel):
    """Declared vs. effective directives, verbatim body prose, and detected policy conflicts."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    location_strategy_source: str = Field(min_length=1)
    track_strategy_source: str = Field(min_length=1)
    declared: dict[str, Any]
    effective: dict[str, Any]
    effective_origins: dict[str, DirectiveOrigin]
    page_limit_mode: PageLimitMode
    location_body_instructions: str = ""
    track_body_instructions: str = ""
    policy_conflicts: list[str] = Field(default_factory=list)


class StrategyDecision(BaseModel):
    """Typed, inspectable Stage 1 Step 3 strategy selection decision."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    location_status: StrategyResolutionStatus
    target_region: str | None
    region_rule_id: str = Field(min_length=1)
    region_reason: str = Field(min_length=1)
    region_candidates: list[StrategyCandidate]
    region_override_applied: bool
    unmatched_locations: list[str] = Field(default_factory=list)

    track_status: StrategyResolutionStatus
    target_track: str | None
    track_rule_id: str = Field(min_length=1)
    track_reason: str = Field(min_length=1)
    track_candidates: list[StrategyCandidate]
    track_override_applied: bool
    positioning_brief: PositioningBrief | None = None

    concurrent_role_policy: ConcurrentRolePolicy | None = None
    concurrent_role_rule_id: str | None = None
    concurrent_role_reason: str | None = None
    timeline_policy_status: TimelinePolicyStatus | None = None
    adr0012_timeline_compliance_note: str = Field(min_length=1)

    directives: StrategyDirectives | None = None
    warnings: list[str] = Field(default_factory=list)

    @field_validator(
        "region_rule_id",
        "region_reason",
        "track_rule_id",
        "track_reason",
        "adr0012_timeline_compliance_note",
    )
    @classmethod
    def _validate_required_strings(cls, value: str) -> str:
        return _require_non_blank(value)

    @field_validator("target_region", "target_track", "concurrent_role_rule_id", "concurrent_role_reason")
    @classmethod
    def _validate_nullable_strings(cls, value: str | None) -> str | None:
        return _reject_blank_optional(value)

    @model_validator(mode="after")
    def _validate_resolution_invariants(self) -> "StrategyDecision":
        if (self.location_status == "resolved") != (self.target_region is not None):
            raise ValueError("target_region must be set iff location_status == 'resolved'.")
        if (self.track_status == "resolved") != (self.target_track is not None):
            raise ValueError("target_track must be set iff track_status == 'resolved'.")

        track_fields = (
            self.positioning_brief,
            self.concurrent_role_policy,
            self.concurrent_role_rule_id,
            self.concurrent_role_reason,
            self.timeline_policy_status,
        )
        if self.track_status == "needs_selection":
            if any(val is not None for val in track_fields):
                raise ValueError(
                    "Positioning and concurrent-role policy fields must be None when track_status == 'needs_selection'."
                )
        elif any(val is None for val in track_fields):
            raise ValueError(
                "Positioning and concurrent-role policy fields must be populated when track_status == 'resolved'."
            )

        both_resolved = self.location_status == "resolved" and self.track_status == "resolved"
        if both_resolved and self.directives is None:
            raise ValueError("directives must be populated when both location and track are resolved.")
        if not both_resolved and self.directives is not None:
            raise ValueError("directives must be None when either location or track needs selection.")
        return self
