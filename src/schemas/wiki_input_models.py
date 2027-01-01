"""Strict Pydantic v2 schemas for the canonical Milestone 4A-Prep wiki input contract."""

from hashlib import sha256
import re
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from schemas.wiki_models import (
    CoercedStrList,
    DateSpan,
    NormalizedEmploymentType,
    OptionalWikiLinkSlug,
    StrictWikiLinkSlug,
    ValidatedDateStr,
    WikiLinkSlugList,
)

DeliveryStatus = Literal["delivered", "in_progress", "planned", "proposed", "mixed", "unknown"]
CandidateAttribution = Literal[
    "primary_author",
    "lead_or_architect",
    "shared_contributor",
    "reviewer_or_sponsor",
    "system_context_only",
    "unknown",
]
ItemDeliveryStatus = Literal["delivered", "in_progress", "planned", "proposed", "unknown"]
ItemAttribution = Literal["candidate_personal", "shared_or_team", "partner_or_external", "unknown"]

VALID_DELIVERY_STATUSES: tuple[str, ...] = ("delivered", "in_progress", "planned", "proposed", "mixed", "unknown")
VALID_CANDIDATE_ATTRIBUTIONS: tuple[str, ...] = (
    "primary_author",
    "lead_or_architect",
    "shared_contributor",
    "reviewer_or_sponsor",
    "system_context_only",
    "unknown",
)
VALID_ITEM_DELIVERY_STATUSES: tuple[str, ...] = ("delivered", "in_progress", "planned", "proposed", "unknown")
VALID_ITEM_ATTRIBUTIONS: tuple[str, ...] = (
    "candidate_personal",
    "shared_or_team",
    "partner_or_external",
    "unknown",
)
ESTABLISHED_CANDIDATE_ATTRIBUTIONS: frozenset[str] = frozenset(
    {"primary_author", "lead_or_architect", "shared_contributor", "reviewer_or_sponsor"}
)

SHA256_HEX_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def compute_markdown_body_sha256(body: str) -> str:
    """Compute canonical SHA-256 hex digest for a Markdown body after YAML frontmatter."""
    normalized = body.replace("\r\n", "\n").replace("\r", "\n").strip()
    return sha256(normalized.encode("utf-8")).hexdigest()


def _parse_date_tuple(date_str: str) -> tuple[int, int, int] | None:
    """Parse YYYY, YYYY-MM, or YYYY-MM-DD into a comparable (year, month, day) tuple."""
    cleaned = date_str.strip()
    if not cleaned or cleaned.lower() == "present":
        return None
    parts = cleaned.split("-")
    if not parts or not parts[0].isdigit():
        return None
    year = int(parts[0])
    month = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 1
    day = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 1
    return (year, month, day)


class CaseStudyContextCard(BaseModel):
    """Version-bound structured discovery/context card for a case study."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1)
    domains: CoercedStrList = Field(min_length=1)
    key_systems: CoercedStrList = Field(default_factory=list)
    scale_metrics: CoercedStrList = Field(default_factory=list)
    limitations: CoercedStrList = Field(default_factory=list)
    body_sha256: str = Field(min_length=64, max_length=64)

    @field_validator("summary")
    @classmethod
    def _strip_summary(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("context_card.summary must be non-empty.")
        return cleaned

    @field_validator("body_sha256")
    @classmethod
    def _validate_sha256(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if not SHA256_HEX_PATTERN.match(cleaned):
            raise ValueError("context_card.body_sha256 must be a 64-character lowercase hex SHA-256 digest.")
        return cleaned


class TenureScopeEntry(BaseModel):
    """Role-specific contribution scope for a multi-role or cross-tenure project."""

    model_config = ConfigDict(extra="forbid")

    experience: StrictWikiLinkSlug
    contribution_dates: DateSpan | None = None
    candidate_attribution: CandidateAttribution
    summary: str = Field(min_length=1)

    @field_validator("summary")
    @classmethod
    def _strip_summary(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("tenure_scopes[].summary must be non-empty.")
        return cleaned


class StrictCaseStudyFrontmatter(BaseModel):
    """Strict canonical frontmatter contract for wiki/case-studies/*.md (Milestone 4A-Prep)."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    type: Literal["case_study"]
    title: str = Field(min_length=1)
    organization: StrictWikiLinkSlug
    related_experience: StrictWikiLinkSlug
    dates: DateSpan
    contribution_dates: DateSpan | None = None
    delivery_status: DeliveryStatus
    status_notes: str | None = None
    candidate_attribution: CandidateAttribution
    attribution_notes: str | None = None
    context_card: CaseStudyContextCard | None = None
    skills: CoercedStrList = Field(min_length=1)
    tags: CoercedStrList = Field(default_factory=list)
    sources: CoercedStrList = Field(min_length=1)
    created: str = ""
    updated: str = ""

    @model_validator(mode="after")
    def _validate_semantic_invariants(self) -> "StrictCaseStudyFrontmatter":
        if not self.dates.start:
            raise ValueError("case_study dates.start is required.")
        if self.contribution_dates is not None and not self.contribution_dates.start:
            raise ValueError("contribution_dates.start is required when contribution_dates is provided.")
        if self.delivery_status in ("mixed", "unknown") and not (self.status_notes or "").strip():
            raise ValueError(f"status_notes is required when delivery_status is '{self.delivery_status}'.")
        if self.candidate_attribution == "unknown" and not (self.attribution_notes or "").strip():
            raise ValueError("attribution_notes is required when candidate_attribution is 'unknown'.")
        if self.candidate_attribution == "system_context_only" and self.context_card is None:
            raise ValueError("context_card is required when candidate_attribution is 'system_context_only'.")
        return self


class StrictProjectFrontmatter(BaseModel):
    """Strict canonical frontmatter contract for wiki/projects/*.md (Milestone 4A-Prep)."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    type: Literal["project"]
    title: str = Field(min_length=1)
    project_nature: Literal["open_source", "side_project", "research_prototype", "enterprise_initiative"]
    status: str = Field(min_length=1)
    organization: OptionalWikiLinkSlug = ""
    organizations: WikiLinkSlugList = Field(default_factory=list)
    related_experience: OptionalWikiLinkSlug = Field(
        default="", validation_alias=AliasChoices("related_experience", "tenure")
    )
    tenures: WikiLinkSlugList = Field(default_factory=list)
    dates: DateSpan = Field(default_factory=DateSpan)
    contribution_dates: DateSpan | None = None
    tenure_scopes: list[TenureScopeEntry] = Field(default_factory=list)
    skills: CoercedStrList = Field(default_factory=list)
    domains: CoercedStrList = Field(default_factory=list)
    sources: CoercedStrList = Field(min_length=1)
    created: str = ""
    updated: str = ""

    @model_validator(mode="after")
    def _validate_tenure_scoping(self) -> "StrictProjectFrontmatter":
        linked = self.declared_experience_slugs()
        if len(linked) > 1:
            scoped = {entry.experience for entry in self.tenure_scopes}
            missing = sorted(set(linked) - scoped)
            if missing:
                raise ValueError(
                    f"Multi-role project must declare tenure_scopes for every linked experience; missing: {missing}."
                )
        if self.contribution_dates is not None and not self.contribution_dates.start:
            raise ValueError("contribution_dates.start is required when contribution_dates is provided.")
        return self

    def declared_experience_slugs(self) -> list[str]:
        """Return deduplicated authoritative experience slugs declared by this project."""
        ordered: list[str] = []
        seen: set[str] = set()
        candidates = [self.related_experience, *self.tenures, *(entry.experience for entry in self.tenure_scopes)]
        for slug in candidates:
            cleaned = slug.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                ordered.append(cleaned)
        return ordered


class StrictPatentFrontmatter(BaseModel):
    """Strict canonical frontmatter contract for wiki/patents/*.md (Milestone 4A-Prep)."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    type: Literal["patent"]
    title: str = Field(min_length=1)
    id: str = Field(min_length=1, validation_alias=AliasChoices("id", "number"))
    inventors: CoercedStrList = Field(min_length=1)
    organization: OptionalWikiLinkSlug = ""
    related_experience: OptionalWikiLinkSlug = Field(
        default="", validation_alias=AliasChoices("related_experience", "tenure")
    )
    filed: ValidatedDateStr = Field(default="", validation_alias=AliasChoices("filed", "filing_date"))
    granted: ValidatedDateStr = Field(
        default="", validation_alias=AliasChoices("granted", "grant_date", "date_granted")
    )
    contribution_period: DateSpan | None = None
    link: str = ""
    skills: CoercedStrList = Field(default_factory=list)
    sources: CoercedStrList = Field(min_length=1)
    created: str = ""
    updated: str = ""

    @model_validator(mode="after")
    def _validate_internal_patent_dates(self) -> "StrictPatentFrontmatter":
        filed_t = _parse_date_tuple(self.filed)
        granted_t = _parse_date_tuple(self.granted)
        if filed_t and granted_t and granted_t < filed_t:
            raise ValueError(f"Patent granted date '{self.granted}' cannot precede filed date '{self.filed}'.")
        return self


class StrictPublicationFrontmatter(BaseModel):
    """Strict canonical frontmatter contract for wiki/publications/*.md (Milestone 4A-Prep)."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    type: Literal["publication"]
    title: str = Field(min_length=1)
    authors: CoercedStrList = Field(min_length=1)
    organization: OptionalWikiLinkSlug = ""
    related_experience: OptionalWikiLinkSlug = Field(
        default="", validation_alias=AliasChoices("related_experience", "tenure")
    )
    date: ValidatedDateStr = ""
    doi: str = ""
    url: str = ""
    venue: str = ""
    skills: CoercedStrList = Field(default_factory=list)
    sources: CoercedStrList = Field(min_length=1)
    created: str = ""
    updated: str = ""


class StrictExperienceFrontmatter(BaseModel):
    """Strict frontmatter contract for wiki/experiences/*.md checked by kb-validate."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    type: Literal["experience"]
    title: str = Field(min_length=1)
    organization: StrictWikiLinkSlug
    location: str = ""
    dates: DateSpan | None = None
    start: ValidatedDateStr = ""
    end: ValidatedDateStr = ""
    employment_type: NormalizedEmploymentType = "Permanent"
    case_studies: WikiLinkSlugList = Field(default_factory=list)
    projects: WikiLinkSlugList = Field(default_factory=list)
    patents: WikiLinkSlugList = Field(default_factory=list)
    publications: WikiLinkSlugList = Field(default_factory=list)
    sources: CoercedStrList = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_experience_dates(self) -> "StrictExperienceFrontmatter":
        has_nested = self.dates is not None and bool(self.dates.start)
        has_top = bool(self.start)
        if not has_nested and not has_top:
            raise ValueError("Experience must declare a valid start date under dates.start.")
        if has_top and not has_nested:
            # Validate chronology on legacy top-level dates too
            DateSpan(start=self.start, end=self.end)
        return self

    def effective_dates(self) -> DateSpan:
        """Return the effective start/end DateSpan from nested dates or top-level start/end."""
        if self.dates is not None and self.dates.start:
            return self.dates
        return DateSpan(start=self.start, end=self.end or "Present")


class WikiValidationIssue(BaseModel):
    """Single structural validation finding reported by kb-validate."""

    model_config = ConfigDict(extra="forbid")

    severity: Literal["error", "warning"]
    rule_code: str = Field(min_length=1)
    file_path: str = Field(min_length=1)
    message: str = Field(min_length=1)


class WikiValidationReport(BaseModel):
    """Aggregated deterministic validation report for a vault or single role bundle."""

    model_config = ConfigDict(extra="forbid")

    wiki_dir: str
    scope: Literal["vault", "role_bundle"]
    role_slug: str | None = None
    checked_files: int = 0
    issues: list[WikiValidationIssue] = Field(default_factory=list)

    @property
    def errors(self) -> list[WikiValidationIssue]:
        """Return all blocking error-level issues."""
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[WikiValidationIssue]:
        """Return all non-blocking warning-level issues."""
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def is_valid(self) -> bool:
        """Return True when zero blocking errors were found."""
        return len(self.errors) == 0


def coerce_frontmatter_date_value(val: Any) -> Any:
    """Convert YAML date/datetime objects inside frontmatter dicts into ISO strings for Pydantic validation."""
    if hasattr(val, "isoformat") and callable(val.isoformat):
        return val.isoformat()
    if isinstance(val, dict):
        return {k: coerce_frontmatter_date_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [coerce_frontmatter_date_value(v) for v in val]
    return val
