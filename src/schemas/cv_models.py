"""Strongly-typed Pydantic v2 models for CV Generation and Ingestion LLM step outputs."""

import re
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AnalyzerOutput(BaseModel):
    """Industry-agnostic 4-Axis HR Job Architecture output from the Strategic Analyzer node."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    persona: str = "Experienced Professional"
    posting_organization_type: Literal["direct_employer", "recruitment_agency", "confidential_client"] = (
        "direct_employer"
    )
    recruitment_agency_name: str | None = None
    target_employer_name: str = "unknown-company"
    target_organization_slug: str = "unknown-company"
    target_role: str = "unknown-role"
    career_stream: Literal["professional_ic", "people_management", "executive", "operations_support"] = (
        "professional_ic"
    )
    career_level: Literal["entry", "mid", "senior", "lead_principal", "manager", "director_vp", "c_level"] = "senior"
    work_mode: Literal["onsite", "hybrid", "remote", "unspecified"] = "unspecified"
    employment_contract: Literal[
        "permanent", "fixed_term", "contract_freelance", "part_time", "internship", "unspecified"
    ] = "unspecified"
    host_country: str | None = None
    locations: list[str] = Field(default_factory=list)
    job_family: str = ""
    industry_domain: str = ""
    employer_archetype: Literal[
        "enterprise_corporate",
        "intrapreneurial_bu",
        "scaleup_growth",
        "early_stage_startup",
        "public_sector_nonprofit",
        "consulting_agency",
        "smb",
    ] = "enterprise_corporate"
    parallel_venture_policy: Literal["strict_single_timeline", "highlight_entrepreneurial"] = "strict_single_timeline"
    keywords: list[str] = Field(default_factory=list)
    expectations: str = "Standard professional CV"
    suggested_region: str = "emea"
    suggested_track: str = ""


class ExperienceScoreOutput(BaseModel):
    """Structured LLM output when scoring a single experience entry against a JD."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    score: int = Field(default=0, ge=0, le=100)
    justification: str = "N/A"


class CompressedSummaryOutput(BaseModel):
    """Structured LLM output for experience compression steps (no YAML frontmatter)."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    summary: str = ""


class SkillBridgingOutput(BaseModel):
    """Structured LLM output mapping required JD skills to equivalent candidate skills."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    mappings: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_flat_dict(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "mappings" in data:
                return data
            return {"mappings": data}
        return data


class RequirementMapping(BaseModel):
    """One typed job requirement extracted from a job description."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    id: str = ""
    text: str = ""
    category: Literal[
        "core_technical",
        "system_architecture",
        "leadership_management",
        "domain_specialization",
        "delivery_methodology",
        "business_impact",
        "cultural_soft_skill",
    ] = "core_technical"
    priority: Literal["essential", "important", "supporting"] = "important"
    weight: float = Field(default=1.0, ge=0.1, le=2.0)
    keywords: list[str] = Field(default_factory=list)
    source_text: str = ""


class RequirementMapperOutput(BaseModel):
    """Structured LLM output for JD requirement extraction."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    requirements: list[RequirementMapping] = Field(default_factory=list)


class BulletSupportLink(BaseModel):
    """Semantic support link between one role bullet and a job requirement."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    requirement_id: str
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    support_strength: Literal["primary", "secondary", "supporting"] = "supporting"
    rationale: str = ""


class BulletRequirementMatch(BaseModel):
    """Semantic requirement mappings for one candidate evidence bullet."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    evidence_id: str
    supports: list[BulletSupportLink] = Field(default_factory=list)


class RoleEvidenceMappingOutput(BaseModel):
    """Structured LLM output for per-role semantic requirement mapping."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    role_relevance_score: int = Field(default=50, ge=0, le=100)
    bullet_mappings: list[BulletRequirementMatch] = Field(default_factory=list)


class ContactHeader(BaseModel):
    """Candidate contact header fields for deterministic top-of-CV rendering."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    full_name: str = ""
    location: str = ""
    phone: str = ""
    email: str = ""
    linkedin_url: str = ""
    github_url: str = ""
    portfolio_url: str = ""


class SkillCategory(BaseModel):
    """A single domain category of skills for the ATS-safe Key Skills bullet list."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    category: str
    skills: list[str] = Field(default_factory=list)

    @field_validator("skills", mode="before")
    @classmethod
    def _coerce_skills_list(cls, val: Any) -> list[str]:
        if isinstance(val, str):
            return [s.strip() for s in val.split(",") if s.strip()]
        if isinstance(val, list):
            return [str(s).strip() for s in val if str(s).strip()]
        return []


class CVRoleEntry(BaseModel):
    """A structured work experience role entry prior to final-stage Markdown/DOCX/PDF formatting."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    title: str
    organization: str = ""
    location: str = ""
    dates_display: str = ""
    employment_type: str = "Permanent"
    scope_summary: str = ""
    bullets: list[str] = Field(default_factory=list)
    bullet_evidence_ids: list[list[str]] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)

    @field_validator("bullets", mode="before")
    @classmethod
    def _coerce_bullets(cls, val: Any) -> list[str]:
        def _strip_marker(raw_text: str) -> str:
            return re.sub(r"^\s*(?:[-•]+|\*+\s+)\s*", "", raw_text).strip()

        if isinstance(val, str):
            return [_strip_marker(line) for line in val.splitlines() if _strip_marker(line)]
        if isinstance(val, list):
            cleaned: list[str] = []
            for item in val:
                if isinstance(item, dict):
                    txt = _strip_marker(str(item.get("text", "")))
                elif hasattr(item, "text"):
                    txt = _strip_marker(str(getattr(item, "text", "")))
                else:
                    txt = _strip_marker(str(item))
                if txt:
                    cleaned.append(txt)
            return cleaned
        return []

    @field_validator("technologies", mode="before")
    @classmethod
    def _coerce_technologies(cls, val: Any) -> list[str]:
        if isinstance(val, str):
            cleaned = val.replace("*Technologies:", "").replace("Technologies:", "").strip(" .*")
            return [t.strip() for t in cleaned.split(",") if t.strip()]
        if isinstance(val, list):
            return [str(t).strip() for t in val if str(t).strip()]
        return []


class EducationItem(BaseModel):
    """A structured education credential entry."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    degree: str
    institution: str = ""
    location: str = ""
    year: str = ""


class PatentOrPublicationItem(BaseModel):
    """A structured patent or technical publication entry."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    identifier: str = ""
    title: str
    organization: str = ""
    year: str = ""


class ProjectItem(BaseModel):
    """A structured open-source or standalone project entry."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    title: str
    nature: str = "Open Source"
    description: str = ""
    url: str = ""


class LanguageItem(BaseModel):
    """A structured spoken language competency entry."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    language: str
    proficiency: str = ""
    cefr: str = ""


class CompressionDecision(BaseModel):
    """Auditable disposition for one or more achievement claims during compression."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    action: Literal["retained", "combined", "omitted"]
    original_claims: list[str] = Field(default_factory=list)
    resulting_claim: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str = ""

    @model_validator(mode="before")
    @classmethod
    def _coerce_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "action" not in normalized and "decision" in normalized:
            normalized["action"] = normalized["decision"]
        if "original_claims" not in normalized:
            if "original_claim" in normalized:
                normalized["original_claims"] = [normalized["original_claim"]]
            elif "claim" in normalized:
                normalized["original_claims"] = [normalized["claim"]]
        return normalized


class BulletPhrasing(BaseModel):
    """Lightly phrased achievement text keyed strictly to one selected evidence ID."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    evidence_id: str
    text: str


class DraftNarrativeOutput(BaseModel):
    """Structured narrative & bullet-phrasing output when roles and evidence IDs are pre-locked."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    contact: ContactHeader = Field(default_factory=ContactHeader)
    professional_summary: str = ""
    skill_categories: list[SkillCategory] = Field(default_factory=list)
    bullet_phrasings: list[BulletPhrasing] = Field(default_factory=list)
    education: list[EducationItem] = Field(default_factory=list)
    patents_and_publications: list[PatentOrPublicationItem] = Field(default_factory=list)
    selected_projects: list[ProjectItem] = Field(default_factory=list)
    languages: list[LanguageItem] = Field(default_factory=list)

    @field_validator("bullet_phrasings", mode="before")
    @classmethod
    def _coerce_bullet_phrasings(cls, val: Any) -> Any:
        if isinstance(val, dict):
            return [
                {"evidence_id": str(ev_id), "text": str(text)}
                for ev_id, text in val.items()
                if ev_id and text
            ]
        return val


class OmittedClaim(BaseModel):
    """One achievement omitted during compression, keyed by its evidence ID."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    evidence_id: str
    reason: str = "Lower relevance to target role."


class CompressionPlanOutput(BaseModel):
    """Compact compression plan keyed by evidence_id; Python builds the exact StructuredCVDocument and manifest."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    professional_summary: str = ""
    omissions: list[OmittedClaim] = Field(default_factory=list)
    rewrites: list[BulletPhrasing] = Field(default_factory=list)

    @field_validator("rewrites", mode="before")
    @classmethod
    def _coerce_rewrites(cls, val: Any) -> Any:
        if isinstance(val, dict):
            return [
                {"evidence_id": str(ev_id), "text": str(text)}
                for ev_id, text in val.items()
                if ev_id and text
            ]
        return val


class StructuredCVDocument(BaseModel):
    """Complete, strongly-typed CV document produced by Drafter/Compressor before final deterministic rendering."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    contact: ContactHeader = Field(default_factory=ContactHeader)
    professional_summary: str = ""
    skill_categories: list[SkillCategory] = Field(default_factory=list)
    experience_roles: list[CVRoleEntry] = Field(default_factory=list)
    earlier_career_roles: list[CVRoleEntry] = Field(default_factory=list)
    education: list[EducationItem] = Field(default_factory=list)
    patents_and_publications: list[PatentOrPublicationItem] = Field(default_factory=list)
    selected_projects: list[ProjectItem] = Field(default_factory=list)
    languages: list[LanguageItem] = Field(default_factory=list)
    compression_manifest: list[CompressionDecision] = Field(default_factory=list)


class ClassifierOutput(BaseModel):
    """Structured LLM output for the ingestion document classifier."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    doc_type: str = "skip"
    reason: str = ""


class ExperienceExtractionOutput(BaseModel):
    """Structured LLM output for experience document extraction."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    roles: list[dict[str, Any]] = Field(default_factory=list)
    education: list[dict[str, Any]] = Field(default_factory=list)
    languages: list[dict[str, Any]] = Field(default_factory=list)
    projects: list[dict[str, Any]] = Field(default_factory=list)
    patents: list[dict[str, Any]] = Field(default_factory=list)
    profile: dict[str, Any] = Field(default_factory=dict)


class CoverLetterExtractionOutput(BaseModel):
    """Structured LLM output for cover letter extraction."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    cover_letters: list[dict[str, Any]] = Field(default_factory=list)


class SupplementalExtractionOutput(BaseModel):
    """Structured LLM output for supplemental/performance note extraction."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    notes: list[dict[str, Any]] = Field(default_factory=list)


class CaseStudyExtractionOutput(BaseModel):
    """Structured LLM output for engineering case study extraction."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    case_study: dict[str, Any] | None = None
