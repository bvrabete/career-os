"""Unit tests for deterministic CV renderer role header cleanup and strategy section ordering."""

from generation.cv_renderer import render_ats_markdown
from generation.state import RegionalStrategy
from generation.strategy import build_role_context_info
from schemas.cv_models import (
    CVRoleEntry,
    ContactHeader,
    EducationItem,
    LanguageItem,
    SkillCategory,
    StructuredCVDocument,
)


def _sample_cv() -> StructuredCVDocument:
    return StructuredCVDocument(
        contact=ContactHeader(
            full_name="Alex Mercer",
            location="Utrecht, Netherlands",
            phone="+31 6 0000 0000",
            email="alex.mercer@example.com",
        ),
        professional_summary="Experienced engineering leader.",
        skill_categories=[
            SkillCategory(category="Cloud", skills=["Kubernetes", "Terraform"]),
        ],
        experience_roles=[
            CVRoleEntry(
                title="Senior Software Engineering Manager at Northstar Systems",
                organization="Northstar Systems",
                location="Rotterdam, Netherlands",
                dates_display="Apr 2024 - Present",
                employment_type="Permanent",
                bullets=["Migrated core services to Kubernetes."],
                bullet_evidence_ids=[["ev_1"]],
            ),
            CVRoleEntry(
                title="Head of Engineering at Scale",
                organization="Vertex Labs",
                location="Utrecht, Netherlands",
                dates_display="Sep 2023 - Mar 2024",
                employment_type="Permanent",
                bullets=["Scaled distributed engineering team."],
                bullet_evidence_ids=[["ev_2"]],
            ),
        ],
        education=[
            EducationItem(degree="MSc in Computer Science", institution="Technical University", year="2010"),
        ],
        languages=[
            LanguageItem(language="English", proficiency="Full Professional Proficiency", cefr="C2"),
        ],
    )


def test_render_ats_markdown_strips_redundant_at_organization_from_title() -> None:
    md = render_ats_markdown(_sample_cv())
    assert "### Senior Software Engineering Manager\n**Northstar Systems**" in md
    assert "### Senior Software Engineering Manager at Northstar Systems" not in md
    assert "### Head of Engineering at Scale\n**Vertex Labs**" in md

    cv_country_suffix = _sample_cv().model_copy(
        update={
            "experience_roles": [
                CVRoleEntry(
                    title="Principal Architect at Northstar Systems Ireland",
                    organization="Northstar Systems",
                    location="Dublin, Ireland",
                    dates_display="Apr 2024 - Present",
                    bullets=["Led platform migration."],
                    bullet_evidence_ids=[["ev_1"]],
                )
            ]
        }
    )
    md_suffix = render_ats_markdown(cv_country_suffix)
    assert "### Principal Architect\n**Northstar Systems**" in md_suffix


def test_regional_strategy_parses_section_order_and_renderer_respects_it() -> None:
    strategy_md = """---
type: strategy-location
title: Synthetic Region Strategy
max_pages: 3
regions:
- SyntheticCountry
---

## CV Format Directives

### Structure & Length
- Section order: Professional Summary -> Work Experience -> Education -> Key Skills -> Languages.
"""
    strategy = RegionalStrategy.from_markdown(strategy_md)
    assert strategy.section_order == ["summary", "experience", "education", "skills", "languages"]

    md = render_ats_markdown(_sample_cv(), section_order=strategy.section_order)
    idx_summary = md.index("## Professional Summary")
    idx_exp = md.index("## Work Experience")
    idx_edu = md.index("## Education")
    idx_skills = md.index("## Key Skills")
    idx_langs = md.index("## Languages")
    assert idx_summary < idx_exp < idx_edu < idx_skills < idx_langs


def test_regional_strategy_parses_language_locale_into_role_context() -> None:
    us_strategy = RegionalStrategy.from_markdown(
        "---\ntype: strategy-location\ntitle: US\nmax_pages: 1\nlanguage_locale: en-US\n---\n"
    )
    eu_strategy = RegionalStrategy.from_markdown(
        "---\ntype: strategy-location\ntitle: EU\nmax_pages: 2\nlanguage_locale: en-GB\n---\n"
    )
    assert us_strategy.language_locale == "en-US"
    assert eu_strategy.language_locale == "en-GB"

    us_ctx = build_role_context_info(
        {"strategy_metadata": us_strategy}, "Subject", "", ["New York"], "", 1, "us-tech", "", "engineering", ""
    )
    eu_ctx = build_role_context_info(
        {"strategy_metadata": eu_strategy}, "Subject", "", ["Amsterdam"], "", 3, "netherlands", "", "engineering", ""
    )
    assert "Language / Spelling Standard: en-US (US English)" in us_ctx
    assert "Language / Spelling Standard: en-GB (UK English)" in eu_ctx


def test_render_ats_markdown_sorts_concurrent_roles_by_start_date_descending() -> None:
    cv = StructuredCVDocument(
        contact=ContactHeader(full_name="Alex Mercer", location="Utrecht", phone="000", email="a@example.com"),
        professional_summary="Summary",
        experience_roles=[
            CVRoleEntry(
                title="Co-Founder and CTO",
                organization="BrightLoop",
                location="Utrecht, Netherlands",
                dates_display="Jul 2017 - Jan 2019",
                employment_type="Startup / Co-Founder",
                bullets=["Launched mobile marketplace."],
                bullet_evidence_ids=[["ev_1"]],
            ),
            CVRoleEntry(
                title="Senior Software Engineer",
                organization="RelayTech",
                location="Rotterdam, Netherlands",
                dates_display="Dec 2017 - May 2018",
                employment_type="Contract",
                bullets=["Optimized network stack."],
                bullet_evidence_ids=[["ev_2"]],
            ),
        ],
    )
    md = render_ats_markdown(cv)
    assert md.index("**RelayTech**") < md.index("**BrightLoop**")

    cv_iso = cv.model_copy(
        update={
            "experience_roles": [
                cv.experience_roles[0].model_copy(update={"dates_display": "2017-07-01 - 2019-01-30"}),
                cv.experience_roles[1].model_copy(update={"dates_display": "2017-12-01 - 2018-05-01"}),
            ]
        }
    )
    md_iso = render_ats_markdown(cv_iso)
    assert md_iso.index("**RelayTech**") < md_iso.index("**BrightLoop**")


def test_render_ats_markdown_sorts_ongoing_advisory_role_by_start_date_not_present() -> None:
    cv = StructuredCVDocument(
        contact=ContactHeader(full_name="Alex Mercer", location="Utrecht", phone="000", email="a@example.com"),
        professional_summary="Summary",
        experience_roles=[
            CVRoleEntry(
                title="Senior Engineering Manager",
                organization="Northstar Systems",
                location="Rotterdam",
                dates_display="Apr 2024 - Present",
                bullets=["Led platform team."],
                bullet_evidence_ids=[["ev_1"]],
            ),
            CVRoleEntry(
                title="Technical Advisor",
                organization="AdvisoryCo",
                location="Remote",
                dates_display="May 2020 - Present",
                employment_type="Advisory",
                bullets=["Advised on architecture."],
                bullet_evidence_ids=[["ev_2"]],
            ),
            CVRoleEntry(
                title="Head of Engineering",
                organization="Vertex Labs",
                location="Amsterdam",
                dates_display="Sep 2023 - Mar 2024",
                employment_type="Contract",
                bullets=["Scaled engineering."],
                bullet_evidence_ids=[["ev_3"]],
            ),
            CVRoleEntry(
                title="Engineering Manager",
                organization="CoreSystems",
                location="Utrecht",
                dates_display="Nov 2021 - Sep 2023",
                bullets=["Managed multi-cloud CI/CD."],
                bullet_evidence_ids=[["ev_4"]],
            ),
        ],
    )
    md = render_ats_markdown(cv)
    assert (
        md.index("**Northstar Systems**")
        < md.index("**Vertex Labs**")
        < md.index("**CoreSystems**")
        < md.index("**AdvisoryCo**")
    )


def test_render_ats_markdown_replaces_banned_buzzwords_in_bullets() -> None:
    cv = _sample_cv().model_copy(
        update={
            "experience_roles": [
                CVRoleEntry(
                    title="Cloud Leader",
                    organization="Northstar Systems",
                    location="Rotterdam",
                    dates_display="May 2020 - Nov 2021",
                    bullets=[
                        "Spearheaded migration to AWS microservices.",
                        "Orchestrated cross-team releases.",
                    ],
                    bullet_evidence_ids=[["ev_1"], ["ev_2"]],
                )
            ],
            "earlier_career_roles": [
                CVRoleEntry(
                    title="Team Leader",
                    organization="LegacySoft",
                    location="Timisoara",
                    dates_display="Apr 1998 - Apr 2000",
                    bullets=["Spearheaded the modernization of legacy systems."],
                    bullet_evidence_ids=[["ev_3"]],
                )
            ],
        }
    )
    md = render_ats_markdown(cv, earlier_career_mode="compact_bullets")
    assert "Spearheaded" not in md
    assert "Orchestrated" not in md
    assert "- Led migration to AWS microservices." in md
    assert "- Coordinated cross-team releases." in md
    assert "Led the modernization of legacy systems." in md
