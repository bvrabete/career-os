"""Typed models for evidence selection and long-form CV matching drafts."""

from typing import Any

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
