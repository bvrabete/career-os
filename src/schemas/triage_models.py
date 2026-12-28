"""Pydantic v2 contracts for HR/ATS review triage and wiki-quality analysis."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

FindingCategory = Literal["wiki_content", "code_pipeline", "jd_gap"]


class ReviewFinding(BaseModel):
    """A single classified finding extracted from an HR/ATS review or scorecard."""

    model_config = ConfigDict(extra="forbid")

    category: FindingCategory
    sub_type: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source_dossier: str = Field(min_length=1)
    target_wiki_files: list[str] = Field(default_factory=list)
    recommended_action: str = Field(default="")


class RoleWikiRewriteTarget(BaseModel):
    """Aggregated rewrite checklist for a specific wiki experience file."""

    model_config = ConfigDict(extra="forbid")

    wiki_file: str = Field(min_length=1)
    role_title: str = Field(default="")
    organization: str = Field(default="")
    finding_count: int = Field(ge=1)
    findings: list[str] = Field(default_factory=list)
    suggested_actions: list[str] = Field(default_factory=list)


class DossierReviewRecord(BaseModel):
    """Parsed review record from a single application dossier."""

    model_config = ConfigDict(extra="forbid")

    company: str = Field(min_length=1)
    role_slug: str = Field(min_length=1)
    review_date: str = Field(min_length=1)
    source_file: Literal["hr_review.md", "audit-scorecard.json"]
    total_score: int = Field(ge=0, le=100)
    passed: bool | None = None
    findings: list[ReviewFinding] = Field(default_factory=list)


class TriageReport(BaseModel):
    """Aggregated HR/ATS review triage report across application dossiers."""

    model_config = ConfigDict(extra="forbid")

    window_days: int | None = None
    dossiers_scanned: int = Field(ge=0)
    reviews_parsed: int = Field(ge=0)
    role_rewrite_targets: list[RoleWikiRewriteTarget] = Field(default_factory=list)
    code_pipeline_issues: list[ReviewFinding] = Field(default_factory=list)
    jd_gaps: list[ReviewFinding] = Field(default_factory=list)
    kb_ingest_recommendations: list[str] = Field(default_factory=list)


class LLMFindingClassification(BaseModel):
    """Structured LLM classification for a single review finding."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    category: FindingCategory
    sub_type: str = Field(min_length=1)
    recommended_action: str = Field(min_length=1)


class LLMTriageBatchOutput(BaseModel):
    """Structured LLM output for batch triage classification and kb-ingest suggestions."""

    model_config = ConfigDict(extra="forbid")

    classifications: list[LLMFindingClassification] = Field(default_factory=list)
    kb_ingest_recommendations: list[str] = Field(default_factory=list)
