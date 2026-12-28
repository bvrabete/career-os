"""Typed models for evidence selection and long-form CV matching drafts."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class SynthesizedBullet(BaseModel):
    """A JD-aligned achievement with requirement and evidence references."""

    text: str
    covered_requirement_ids: list[str] = Field(default_factory=list)
    source_refs: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    is_sole_requirement_support: bool = False
    priority_score: float = 0.0


class SynthesizedRole(BaseModel):
    """A role and its synthesized evidence bullets in the matching draft."""

    role_slug: str
    title: str
    organization: str
    location: str = ""
    dates_display: str = ""
    employment_type: str = "Permanent"
    is_old_role: bool = False
    scope_summary: str = ""
    technologies: list[str] = Field(default_factory=list)
    bullets: list[SynthesizedBullet] = Field(default_factory=list)


class TailoredLongDraft(BaseModel):
    """Requirement-mapped long draft before final page-budget shaping."""

    hiring_thesis: str = ""
    executive_summary_draft: str = ""
    synthesized_roles: list[SynthesizedRole] = Field(default_factory=list)
    standalone_projects: list[str] = Field(default_factory=list)
    standalone_patents_publications: list[str] = Field(default_factory=list)
    selected_non_role_entities: list[dict[str, Any]] = Field(default_factory=list)


class ExperienceRecord(BaseModel):
    """Typed experience record passed from retrieval to requirement mapping without regex re-parsing."""

    slug: str
    title: str
    organization: str = ""
    location: str = ""
    dates_display: str = ""
    employment_type: str = "Permanent"
    score: float = 0.7
    achievements: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    source_ref: str = ""
    linked_case_studies: list[str] = Field(default_factory=list)
    linked_projects: list[str] = Field(default_factory=list)
    linked_published_works: list[str] = Field(default_factory=list)


class CaseStudyRecord(BaseModel):
    """Typed case-study record preserving structured Impact, Architecture, and Context sections."""

    slug: str
    title: str
    related_experience: str = ""
    sources: list[str] = Field(default_factory=list)
    source_ref: str = ""
    context_summary: str = ""
    architecture_points: list[str] = Field(default_factory=list)
    impact_points: list[str] = Field(default_factory=list)
    attribution_notes: str = ""
    keyword_score: int = 0


class AssetRecord(BaseModel):
    """Typed non-role wiki asset record (project, patent, publication, or note)."""

    slug: str
    asset_type: Literal["project", "patent", "publication", "note"]
    title: str
    body: str = ""
    sources: list[str] = Field(default_factory=list)
    source_ref: str = ""
    related_experience: str = ""
    score: float = 0.5
