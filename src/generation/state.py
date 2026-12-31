"""State definition and Pydantic schemas for the CV generation pipeline."""

from dataclasses import dataclass, field
import re
from typing import Any, Literal, TypedDict
from pydantic import BaseModel, Field
import yaml

from schemas.analysis_models import (
    EligibilityConstraint,
    InferredJobContext,
    JobAnalysis,
    LeadershipAssessment,
    MatchLogic,
    SourceQuoteStatus,
    StatedJobFacts,
    StatedRequirementLevel,
)
from schemas.strategy_models import (
    StrategyCandidate,
    StrategyDecision,
    StrategyDirectives,
    TimelinePolicyStatus,
)
from schemas.cv_models import (
    ContactHeader,
    CVRoleEntry,
    EducationItem,
    LanguageItem,
    PatentOrPublicationItem,
    ProjectItem,
    SkillCategory,
    StructuredCVDocument,
)
from schemas.evidence_models import SynthesizedBullet, SynthesizedRole, TailoredLongDraft
from schemas.wiki_models import (
    ATSScorecard,
    AuditOutput,
    RoleEvidenceBundle,
)


VALID_EARLIER_CAREER_MODES = ("omit", "relevant_only", "compact_bullets", "compact_h3")


@dataclass
class EarlierCareerPolicy:
    """Strategy-driven policy for handling roles ending >= cutoff_years_since_end ago."""

    cutoff_years_since_end: int = 15
    anchor_tenure_min_years: float = 5.0
    relevance_promotion_threshold: int = 75
    render_mode: str = "compact_bullets"
    include_technologies_line: bool = False

    @classmethod
    def from_dict(cls, raw: Any) -> "EarlierCareerPolicy":
        """Parse an optional earlier_career_policy YAML mapping with safe defaults."""
        if not isinstance(raw, dict):
            return cls()
        mode = str(raw.get("render_mode", "compact_bullets")).strip().lower()
        if mode not in VALID_EARLIER_CAREER_MODES:
            mode = "compact_bullets"
        try:
            cutoff = int(raw.get("cutoff_years_since_end", 15))
        except (ValueError, TypeError):
            cutoff = 15
        try:
            anchor_yrs = float(raw.get("anchor_tenure_min_years", 5.0))
        except (ValueError, TypeError):
            anchor_yrs = 5.0
        try:
            promo = int(raw.get("relevance_promotion_threshold", 75))
        except (ValueError, TypeError):
            promo = 75
        return cls(
            cutoff_years_since_end=max(5, cutoff),
            anchor_tenure_min_years=max(1.0, anchor_yrs),
            relevance_promotion_threshold=max(0, min(100, promo)),
            render_mode=mode,
            include_technologies_line=bool(raw.get("include_technologies_line", False)),
        )


_SECTION_ALIASES: dict[str, str] = {
    "professional summary": "summary",
    "summary": "summary",
    "profile": "summary",
    "key skills": "skills",
    "skills": "skills",
    "core competencies": "skills",
    "work experience": "experience",
    "experience": "experience",
    "professional experience": "experience",
    "earlier career": "earlier_career",
    "patents & publications": "patents",
    "patents and publications": "patents",
    "patents": "patents",
    "selected projects": "projects",
    "projects": "projects",
    "education": "education",
    "languages": "languages",
}


def _normalize_section_token(raw: str) -> str:
    cleaned = re.sub(r"[^a-z&\s_]", "", raw.strip().lower())
    cleaned = " ".join(cleaned.split())
    return _SECTION_ALIASES.get(cleaned, "")


def _parse_section_order(fm: dict[str, Any], body: str) -> list[str]:
    """Parse canonical section order from strategy frontmatter or markdown body directive."""
    raw_items: list[str] = []
    fm_order = fm.get("section_order")
    if isinstance(fm_order, list):
        raw_items = [str(item) for item in fm_order if item is not None]
    else:
        match = re.search(r"Section\s+order\s*:\s*([^\n]+)", body, re.IGNORECASE)
        if match:
            raw_line = match.group(1).strip().rstrip(".")
            raw_items = re.split(r"\s*(?:->|,|>)\s*", raw_line)

    result: list[str] = []
    for item in raw_items:
        key = _normalize_section_token(item)
        if key and key not in result:
            result.append(key)
    return result


@dataclass
class RegionalStrategy:
    """Strongly-typed representation of a regional CV tailoring strategy."""

    type: str = "strategy"
    title: str = ""
    region: list[str] = field(default_factory=list)
    focus: list[str] = field(default_factory=list)
    pdf_template: str = "templates/base.css"
    max_pages: int = 2
    earlier_career_policy: EarlierCareerPolicy = field(default_factory=EarlierCareerPolicy)
    section_order: list[str] = field(default_factory=list)
    language_locale: str = ""
    created: str = ""
    updated: str = ""
    body: str = ""

    @classmethod
    def from_markdown(cls, text: str) -> "RegionalStrategy":
        """Parse raw markdown content with frontmatter into a RegionalStrategy."""
        fm_match = re.match(r"^---\n(.*?)\n---", text, re.DOTALL)
        if not fm_match:
            return cls(body=text)

        frontmatter_str = fm_match.group(1)
        body_text = text[fm_match.end() :].strip()

        try:
            fm = yaml.safe_load(frontmatter_str) or {}
        except Exception:
            fm = {}

        if not isinstance(fm, dict):
            fm = {}

        # Support both 'region' and 'regions' keys across strategy files
        region_raw = fm.get("region") if "region" in fm else fm.get("regions", [])
        if isinstance(region_raw, list):
            region_list = [str(r) for r in region_raw if r is not None]
        elif region_raw:
            region_list = [str(region_raw)]
        else:
            region_list = []

        focus_raw = fm.get("focus", [])
        focus_list = (
            [str(f) for f in focus_raw] if isinstance(focus_raw, list) else ([str(focus_raw)] if focus_raw else [])
        )

        try:
            max_pages = int(fm.get("max_pages", 2))
        except (ValueError, TypeError):
            max_pages = 2

        return cls(
            type=str(fm.get("type", "strategy")),
            title=str(fm.get("title", "")),
            region=region_list,
            focus=focus_list,
            pdf_template=str(fm.get("pdf_template", "templates/base.css")),
            max_pages=max_pages,
            earlier_career_policy=EarlierCareerPolicy.from_dict(fm.get("earlier_career_policy")),
            section_order=_parse_section_order(fm, body_text),
            language_locale=str(fm.get("language_locale") or fm.get("locale") or "").strip(),
            created=str(fm.get("created", "")),
            updated=str(fm.get("updated", "")),
            body=body_text,
        )


@dataclass
class TrackStrategy:
    """Strongly-typed representation of a career track CV tailoring strategy."""

    type: str = "strategy-track"
    title: str = ""
    seniority_levels: list[str] = field(default_factory=list)
    archetype: str = ""
    focus: list[str] = field(default_factory=list)
    org_culture: str = "corporate"
    created: str = ""
    updated: str = ""
    body: str = ""

    @classmethod
    def from_markdown(cls, text: str) -> "TrackStrategy":
        """Parse raw markdown content with frontmatter into a TrackStrategy."""
        fm_match = re.match(r"^---\n(.*?)\n---", text, re.DOTALL)
        if not fm_match:
            return cls(body=text)

        frontmatter_str = fm_match.group(1)
        body_text = text[fm_match.end() :].strip()

        try:
            fm = yaml.safe_load(frontmatter_str) or {}
        except Exception:
            fm = {}

        if not isinstance(fm, dict):
            fm = {}

        seniority_raw = fm.get("seniority_levels", [])
        seniority_list = (
            [str(s) for s in seniority_raw]
            if isinstance(seniority_raw, list)
            else ([str(seniority_raw)] if seniority_raw else [])
        )

        focus_raw = fm.get("focus", [])
        focus_list = (
            [str(f) for f in focus_raw] if isinstance(focus_raw, list) else ([str(focus_raw)] if focus_raw else [])
        )

        org_culture_raw = str(fm.get("org_culture", "")).strip().lower()
        if not org_culture_raw:
            title_lower = str(fm.get("title", "")).lower()
            archetype_lower = str(fm.get("archetype", "")).lower()
            if any(k in title_lower or k in archetype_lower for k in ["startup", "founding", "founder"]):
                org_culture_raw = "startup"
            else:
                org_culture_raw = "corporate"

        return cls(
            type=str(fm.get("type", "strategy-track")),
            title=str(fm.get("title", "")),
            seniority_levels=seniority_list,
            archetype=str(fm.get("archetype", "")),
            focus=focus_list,
            org_culture=org_culture_raw,
            created=str(fm.get("created", "")),
            updated=str(fm.get("updated", "")),
            body=body_text,
        )


class RequirementSupport(BaseModel):
    """Semantic or keyword support relationship between an evidence item and a requirement."""

    requirement_id: str
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    support_strength: Literal["primary", "secondary", "supporting"] = "supporting"
    rationale: str = ""


class JobRequirement(BaseModel):
    """Explicit, typed, traceable requirement extracted from a target job description."""

    id: str
    text: str
    category: Literal[
        "core_technical",
        "system_architecture",
        "leadership_management",
        "domain_specialization",
        "delivery_methodology",
        "business_impact",
        "cultural_soft_skill",
    ] = "core_technical"
    stated_requirement_level: StatedRequirementLevel = "stated_unlabeled"
    source_section: str | None = None
    employer_label_text: str | None = None
    priority: Literal["essential", "important", "supporting"] = "important"
    weight: float = Field(default=1.0, ge=0.1, le=2.0)
    match_logic: MatchLogic = "all"
    alternatives: list[str] = Field(default_factory=list)
    caveat: str | None = None
    required_ownership: str | None = None
    importance_rationale: str = ""
    keywords: list[str] = Field(default_factory=list)
    source_text: str = ""
    additional_source_texts: list[str] = Field(default_factory=list)
    source_quote_verified: bool = True
    source_quote_status: SourceQuoteStatus = "exact_match"
    source_section_verified: bool | None = None
    employer_label_verified: bool | None = None
    eligible_for_selection: bool = True
    notes: str = ""


class EvidenceItem(BaseModel):
    """Normalized atomic unit of evidence (achievement bullet, project, patent, publication, case_study, note) for selection."""

    id: str
    source_ref: str
    source_files: list[str] = Field(default_factory=list)
    source_type: Literal["experience", "project", "patent", "publication", "case_study", "note"]
    parent_role_slug: str = ""
    role_or_project: str
    text: str
    existing_role_score: float = 0.0
    keyword_relevance: float = 0.0
    impact_assessment: float = 0.5
    evidence_confidence: float = 1.0
    estimated_words: int = 0
    supports: list[RequirementSupport] = Field(default_factory=list)
    redundancy_group: str = ""
    is_sole_requirement_support: bool = False
    priority_score: float = 0.0
    selection_status: Literal["selected", "marginal_pass", "excluded"] = "excluded"
    selection_reason: str = ""
    exclusion_reason: str = ""


class SelectionConfig(BaseModel):
    """Knapsack optimization configuration parameters."""

    target_page_budget: int = 2
    content_budget_words: int = 700
    alpha_marginal_coverage: float = 0.50
    beta_evidence_quality: float = 0.30
    gamma_role_calibration: float = 0.20
    redundancy_penalty_multiplier: float = 0.60
    min_essential_coverage_ratio: float = 0.85
    max_bullets_primary_role: int | None = None
    max_bullets_secondary_role: int | None = None
    primary_role_key: str = ""


class SelectionManifest(BaseModel):
    """Machine-readable evidence selection record informing Drafter and Auditor."""

    schema_version: str = "1.0.0"
    run_id: str = ""
    content_budget_words: int = 700
    estimated_selected_words: int = 0
    requirements: list[JobRequirement] = Field(default_factory=list)
    excluded_unverified_requirements: list[JobRequirement] = Field(default_factory=list)
    selected_evidence: list[EvidenceItem] = Field(default_factory=list)
    uncovered_requirements: list[JobRequirement] = Field(default_factory=list)
    excluded_evidence: list[EvidenceItem] = Field(default_factory=list)
    sole_support_evidence_ids: list[str] = Field(default_factory=list)
    coverage_summary: dict[str, float] = Field(default_factory=dict)
    selection_config: SelectionConfig = Field(default_factory=SelectionConfig)


class CVPipelineState(TypedDict, total=False):
    """The state dictionary passed between nodes in the CV generation LangGraph."""

    job_description: str
    job_description_raw: str
    job_analysis: dict[str, Any]
    strategy_decision: dict[str, Any]
    stage1_run_metadata: dict[str, dict[str, Any]]
    traceability_warnings: list[str]
    excluded_unverified_requirements: list[dict[str, Any]]
    eligibility_constraints: list[dict[str, Any]]
    archive_organization_slug: str
    unnamed_employer_descriptor: str | None
    target_persona: str
    posting_organization_type: str
    recruitment_agency_name: str | None
    target_employer_name: str
    career_stream: str
    career_level: str
    work_mode: str
    employment_contract: str
    host_country: str | None
    job_family: str
    industry_domain: str
    employer_archetype: str
    parallel_venture_policy: str
    target_region: str
    target_track: str
    target_locations: list[str]
    cv_expectations: str
    primary_keywords: list[str]
    selected_entries: list[str]
    role_bundles: list[dict[str, Any]]
    long_draft: dict[str, Any] | None
    education_entries: list[str]
    typed_education: list[dict[str, Any]]
    skills_entries: list[str]
    all_candidate_skills: list[str]
    typed_languages: list[dict[str, Any]]
    voice_guide: str
    strategy_info: str
    strategy_metadata: RegionalStrategy
    track_strategy_info: str
    track_strategy_metadata: TrackStrategy
    pdf_template: str
    docx_template: str
    structured_cv: dict[str, Any] | None
    draft_cv: str
    audit_feedback: str
    refiner_feedback: str
    iteration_count: int
    max_iterations: int
    compression_count: int
    interactive: bool
    ats_scorecard: dict[str, Any]
    total_words: int
    total_bullet_lines: int
    budget_overflow_warning: str
    strategy_override: str
    track_override: str
    projects_entries: list[str]
    published_works_entries: list[str]
    notes_entries: list[str]
    case_studies_entries: list[str]
    typed_experiences: list[dict[str, Any]]
    typed_case_studies: list[dict[str, Any]]
    typed_projects: list[dict[str, Any]]
    typed_published_works: list[dict[str, Any]]
    typed_notes: list[dict[str, Any]]
    few_shot_examples: list[str]
    skill_bridging_map: dict[str, str]
    languages_entries: list[str]
    target_organization_slug: str
    target_role: str
    requirements: list[dict[str, Any]]
    candidate_evidence: list[dict[str, Any]]
    selection_manifest: dict[str, Any] | None
    evidence_validation: dict[str, Any]
    hr_review_critique: str
    hr_review_status: str
    audit_revision_count: int


__all__ = [
    "RegionalStrategy",
    "TrackStrategy",
    "RequirementSupport",
    "JobRequirement",
    "EligibilityConstraint",
    "MatchLogic",
    "EvidenceItem",
    "SelectionConfig",
    "SelectionManifest",
    "CVPipelineState",
    "StatedJobFacts",
    "LeadershipAssessment",
    "InferredJobContext",
    "JobAnalysis",
    "StrategyCandidate",
    "StrategyDecision",
    "StrategyDirectives",
    "TimelinePolicyStatus",
    "StatedRequirementLevel",
    "SourceQuoteStatus",
    "ATSScorecard",
    "AuditOutput",
    "RoleEvidenceBundle",
    "SynthesizedBullet",
    "SynthesizedRole",
    "TailoredLongDraft",
    "ContactHeader",
    "CVRoleEntry",
    "EducationItem",
    "LanguageItem",
    "PatentOrPublicationItem",
    "ProjectItem",
    "SkillCategory",
    "StructuredCVDocument",
]
