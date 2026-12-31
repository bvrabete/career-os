"""Offline unit tests for Stage 1 Step 3 (StrategyDecision schemas and deterministic strategy_selection)."""

from pathlib import Path
from typing import Any

from pydantic import ValidationError
import pytest

from generation.node_helpers import _load_and_resolve_experience_files
from generation.strategy_selection import (
    build_strategy_decision,
    load_validated_location_strategies,
    load_validated_track_strategies,
    node_strategy_selector,
)
from schemas.analysis_models import JobAnalysis
from schemas.strategy_models import PositioningBrief, StrategyCandidate, StrategyDecision, StrategyDirectives


def _write_strategy_wiki(tmp_path: Path) -> Path:
    loc_dir = tmp_path / "wiki" / "strategies" / "locations"
    trk_dir = tmp_path / "wiki" / "strategies" / "tracks"
    loc_dir.mkdir(parents=True)
    trk_dir.mkdir(parents=True)

    (loc_dir / "netherlands.md").write_text(
        "---\n"
        "type: strategy-location\n"
        "title: Netherlands Strategy\n"
        "regions: [Netherlands, Amsterdam, Utrecht, Delft]\n"
        "aliases: [nl, netherlands, dutch]\n"
        "is_fallback: false\n"
        "max_pages: 3\n"
        "page_limit_mode: preferred\n"
        "section_order: [summary, skills, experience, education, languages]\n"
        "pdf_template: templates/nl_modern.css\n"
        "language_locale: en-GB\n"
        "---\n"
        "# Netherlands\n"
        "## Relocation & Availability\n"
        "- Based in Ireland (Local contact: +31 63 121 7786), relocating to [Target Area].\n"
        "- Target 3 pages (preferred).\n",
        encoding="utf-8",
    )
    (loc_dir / "germany.md").write_text(
        "---\n"
        "type: strategy-location\n"
        "title: Germany Strategy\n"
        "regions: [Germany, Berlin, Munich]\n"
        "aliases: [de, germany, dach]\n"
        "is_fallback: false\n"
        "max_pages: 3\n"
        "page_limit_mode: preferred\n"
        "section_order: [summary, skills, experience, education, languages]\n"
        "pdf_template: templates/base.css\n"
        "---\n# Germany\n- STRICTLY 3 pages maximum.\n",
        encoding="utf-8",
    )
    (loc_dir / "global-remote.md").write_text(
        "---\n"
        "type: strategy-location\n"
        "title: Global Remote\n"
        "regions: [Global, Remote, Anywhere]\n"
        "aliases: [global-remote, remote]\n"
        "is_fallback: false\n"
        "max_pages: 2\n"
        "page_limit_mode: preferred\n"
        "section_order: [summary, skills, experience, education, languages]\n"
        "pdf_template: templates/base.css\n"
        "---\n# Global Remote\n- Emphasize async collaboration.\n",
        encoding="utf-8",
    )
    (loc_dir / "emea.md").write_text(
        "---\n"
        "type: strategy-location\n"
        "title: EMEA Strategy\n"
        "regions: [EMEA, EU, Europe]\n"
        "aliases: [emea, europe, eu]\n"
        "is_fallback: true\n"
        "max_pages: 2\n"
        "page_limit_mode: preferred\n"
        "section_order: [summary, skills, experience, education, languages]\n"
        "pdf_template: templates/emea_tech.css\n"
        "---\n# EMEA\n- Collaborative remote delivery.\n",
        encoding="utf-8",
    )

    (trk_dir / "general-engineering.md").write_text(
        "---\n"
        "type: strategy-track\n"
        "title: Senior IC Track\n"
        "archetype: Hands-On Craftsmanship\n"
        "focus: [Direct Delivery, Clean Design]\n"
        "career_stream: professional_ic\n"
        "career_levels: [entry, mid, senior]\n"
        "seniority_levels: [Senior Software Engineer, Specialist]\n"
        "org_culture: corporate\n"
        "concurrent_role_policy: primary_focus\n"
        "---\n# Senior IC\n",
        encoding="utf-8",
    )
    (trk_dir / "staff-principal.md").write_text(
        "---\n"
        "type: strategy-track\n"
        "title: Staff & Principal Track\n"
        "archetype: Domain Leadership & Systems Architecture\n"
        "focus: [High Scale, Cross-Team Leverage, Complex Design]\n"
        "career_stream: professional_ic\n"
        "career_levels: [lead_principal]\n"
        "seniority_levels: [Staff, Principal, Lead Architect]\n"
        "org_culture: corporate\n"
        "concurrent_role_policy: primary_focus\n"
        "---\n# Staff/Principal\n- Emphasize architectural leverage.\n",
        encoding="utf-8",
    )
    (trk_dir / "startup-founding-engineer.md").write_text(
        "---\n"
        "type: strategy-track\n"
        "title: Startup Founding Builder\n"
        "archetype: Zero-to-One Builder\n"
        "focus: [Zero-to-One, Product Velocity]\n"
        "career_stream: professional_ic\n"
        "career_levels: [senior, lead_principal]\n"
        "seniority_levels: [Founding Engineer, Co-Founder]\n"
        "org_culture: startup\n"
        "concurrent_role_policy: highlight_ventures\n"
        "---\n# Startup\n- Highlight co-founded ventures.\n",
        encoding="utf-8",
    )
    (trk_dir / "engineering-management.md").write_text(
        "---\n"
        "type: strategy-track\n"
        "title: Engineering Management\n"
        "archetype: People Leadership & Operational Delivery\n"
        "focus: [Team Delivery, Hiring, Mentorship]\n"
        "career_stream: people_management\n"
        "career_levels: [manager, director_vp]\n"
        "seniority_levels: [Engineering Manager, Senior Manager]\n"
        "org_culture: corporate\n"
        "concurrent_role_policy: primary_focus\n"
        "---\n# EM\n- Quantify team scope and delivery cadence.\n",
        encoding="utf-8",
    )
    (trk_dir / "executive.md").write_text(
        "---\n"
        "type: strategy-track\n"
        "title: Executive Track\n"
        "archetype: Enterprise Strategy & Transformation\n"
        "focus: [Business Alignment, Org Design]\n"
        "career_stream: executive\n"
        "career_levels: [director_vp, c_level]\n"
        "seniority_levels: [VP, Director, CTO]\n"
        "org_culture: corporate\n"
        "concurrent_role_policy: primary_focus\n"
        "---\n# Exec\n- Highlight enterprise strategy.\n",
        encoding="utf-8",
    )
    return tmp_path


def _make_analysis(
    *,
    role: str = "AI Engineering Lead",
    host_country: str | None = "Netherlands",
    locations: list[str] | None = None,
    work_mode: str = "unspecified",
    working_schedule: str | None = None,
    career_stream: str = "professional_ic",
    career_level: str = "lead_principal",
    role_balance: str = "hands_on_tech_lead",
    people_signals: list[str] | None = None,
    employer_archetype: str = "enterprise_corporate",
) -> JobAnalysis:
    return JobAnalysis.model_validate(
        {
            "stated": {
                "posting_organization_type": "direct_employer",
                "recruitment_agency_name": None,
                "target_employer_name": "Example Corp",
                "target_organization_slug": "example-corp",
                "unnamed_employer_descriptor": None,
                "target_role": role,
                "locations": locations if locations is not None else ["Amsterdam, Netherlands"],
                "host_country": host_country,
                "work_mode": work_mode,
                "employment_contract": "unspecified",
                "working_schedule": working_schedule,
                "stated_responsibilities": ["Deliver platform systems"],
            },
            "inferred": {
                "persona": "Experienced engineering leader.",
                "career_stream": career_stream,
                "career_level": career_level,
                "leadership": {
                    "has_direct_reports": "not_stated",
                    "role_balance": role_balance,
                    "people_management_signals": people_signals if people_signals is not None else [],
                    "technical_leadership_signals": ["Own architecture"],
                    "assessment_summary": "Technical leadership summary.",
                },
                "job_family": "Software Engineering",
                "industry_domain": None,
                "employer_archetype": employer_archetype,
                "keywords": ["Python", "AWS"],
                "expectations": None,
                "interpretation_notes": [],
            },
        }
    )


class TestStrategyModelsContract:
    """Verify strict StrategyCandidate and StrategyDecision invariants."""

    def test_candidate_match_kind_invariants(self) -> None:
        with pytest.raises(ValidationError, match="matched_candidate"):
            StrategyCandidate(slug="netherlands", match_kind="matched_candidate", rule_id=None, fit_reason=None)
        with pytest.raises(ValidationError, match="available_option"):
            StrategyCandidate(
                slug="netherlands",
                match_kind="available_option",
                rule_id="L1",
                fit_reason="Should not fabricate fit_reason",
            )
        opt = StrategyCandidate(slug="netherlands", match_kind="available_option", rule_id=None, fit_reason=None)
        assert opt.fit_reason is None

    def test_decision_rejects_policy_when_track_unresolved(self) -> None:
        with pytest.raises(ValidationError, match="Positioning and concurrent-role"):
            StrategyDecision(
                location_status="resolved",
                target_region="netherlands",
                region_rule_id="L1",
                region_reason="Matched Netherlands",
                region_candidates=[
                    StrategyCandidate(slug="netherlands", match_kind="matched_candidate", rule_id="L1", fit_reason="NL")
                ],
                region_override_applied=False,
                track_status="needs_selection",
                target_track=None,
                track_rule_id="T_unmatched",
                track_reason="Unmatched",
                track_candidates=[
                    StrategyCandidate(
                        slug="staff-principal",
                        match_kind="available_option",
                        rule_id=None,
                        fit_reason=None,
                    )
                ],
                track_override_applied=False,
                concurrent_role_policy="primary_focus",
                concurrent_role_rule_id="V3",
                concurrent_role_reason="Should fail",
                timeline_policy_status="dates_preserved_selection_deferred",
                adr0012_timeline_compliance_note="Unresolved.",
                directives=None,
            )


class TestStrategySelectionRules:
    """Verify L0-L3, T0-T3, V1-V3, unmatched locations, PositioningBrief, body conflicts, and fail-fast."""

    def test_missing_required_frontmatter_fails_fast_with_kb_fix_hint(self, tmp_path: Path) -> None:
        wiki = _write_strategy_wiki(tmp_path)
        (wiki / "wiki" / "strategies" / "locations" / "broken.md").write_text(
            "---\ntype: strategy-location\nregions: [Spain]\n---\n# Broken\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="kb-fix"):
            load_validated_location_strategies(wiki)

        (wiki / "wiki" / "strategies" / "tracks" / "broken-track.md").write_text(
            "---\ntype: strategy-track\ntitle: Broken\n---\n# Broken\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="kb-fix"):
            load_validated_track_strategies(wiki)

    def test_invalid_overrides_fail_fast(self, tmp_path: Path) -> None:
        wiki = _write_strategy_wiki(tmp_path)
        analysis = _make_analysis()
        with pytest.raises(ValueError, match="Invalid location strategy override"):
            build_strategy_decision(analysis, wiki, strategy_override="mars")
        with pytest.raises(ValueError, match="Invalid career track override"):
            build_strategy_decision(analysis, wiki, track_override="nonexistent-track")

    def test_resolves_ikea_with_directives_body_and_team_building_emphasis(self, tmp_path: Path) -> None:
        wiki = _write_strategy_wiki(tmp_path)
        analysis = _make_analysis(
            role="AI Engineering Lead",
            host_country="Netherlands",
            locations=["Delft, Netherlands"],
            career_stream="professional_ic",
            career_level="lead_principal",
            people_signals=["Opportunity to build and grow a team of AI engineers"],
            employer_archetype="enterprise_corporate",
        )
        decision, _loc, _trk = build_strategy_decision(analysis, wiki)
        assert decision.location_status == "resolved"
        assert decision.target_region == "netherlands"
        assert decision.unmatched_locations == []
        assert decision.target_track == "staff-principal"
        assert decision.concurrent_role_policy == "primary_focus"
        assert decision.timeline_policy_status == "dates_preserved_selection_deferred"
        assert isinstance(decision.positioning_brief, PositioningBrief)
        assert decision.positioning_brief.secondary_track is None
        assert decision.positioning_brief.secondary_emphasis is not None
        assert "build and grow a team" in decision.positioning_brief.secondary_emphasis
        assert isinstance(decision.directives, StrategyDirectives)
        assert decision.directives.page_limit_mode == "preferred"
        assert decision.directives.effective_origins["section_order"] == "declared_frontmatter"
        assert decision.directives.effective_origins["concurrent_role_policy"] == "declared_frontmatter"
        assert "Relocation & Availability" in decision.directives.location_body_instructions
        assert "architectural leverage" in decision.directives.track_body_instructions
        assert any("candidate-specific contact or relocation" in c for c in decision.directives.policy_conflicts)

    def test_itds_unmatched_host_country_poland_warns_while_resolving_global_remote(self, tmp_path: Path) -> None:
        wiki = _write_strategy_wiki(tmp_path)
        analysis = _make_analysis(
            role="Principal Python Cloud Platform Engineer",
            host_country="Poland",
            locations=["Anywhere (Remote)", "Poland"],
            work_mode="remote",
            career_stream="professional_ic",
            career_level="lead_principal",
        )
        decision, _loc, _trk = build_strategy_decision(analysis, wiki)
        assert decision.location_status == "resolved"
        assert decision.target_region == "global-remote"
        assert decision.region_rule_id == "L2_locations_specific"
        assert decision.unmatched_locations == ["Poland"]
        assert any("host_country 'Poland'" in w for w in decision.warnings)
        assert any("Unmatched stated location(s)" in w and "Poland" in w for w in decision.warnings)

    def test_goodhabitz_tie_surfaces_unmatched_madrid(self, tmp_path: Path) -> None:
        wiki = _write_strategy_wiki(tmp_path)
        analysis = _make_analysis(
            role="Senior Engineering Manager",
            host_country=None,
            locations=["Netherlands", "Madrid", "Berlin"],
            career_stream="people_management",
            career_level="manager",
            role_balance="management_focused",
        )
        decision, loc, trk = build_strategy_decision(analysis, wiki)
        assert decision.location_status == "needs_selection"
        assert loc is None
        assert decision.region_rule_id == "L2_locations_tie"
        assert {c.slug for c in decision.region_candidates} == {"netherlands", "germany"}
        assert decision.unmatched_locations == ["Madrid"]
        assert any("Madrid" in w for w in decision.warnings)
        assert trk is not None and trk.slug == "engineering-management"
        assert decision.directives is None

    def test_unmatched_location_and_track_expose_available_options_with_null_fit_reason(self, tmp_path: Path) -> None:
        wiki = _write_strategy_wiki(tmp_path)
        analysis = _make_analysis(
            role="Operations Coordinator",
            host_country="Japan",
            locations=["Tokyo, Japan"],
            career_stream="unspecified",
            career_level="unspecified",
            role_balance="unspecified",
        )
        decision, _loc, _trk = build_strategy_decision(analysis, wiki)
        assert decision.location_status == "needs_selection"
        assert decision.unmatched_locations == ["Japan", "Tokyo, Japan"]
        assert all(c.match_kind == "available_option" and c.fit_reason is None for c in decision.region_candidates)
        assert decision.track_status == "needs_selection"
        assert all(c.match_kind == "available_option" and c.fit_reason is None for c in decision.track_candidates)
        assert decision.positioning_brief is None
        assert decision.concurrent_role_policy is None
        assert decision.timeline_policy_status is None
        assert decision.directives is None

    def test_early_stage_startup_resolves_startup_track_and_highlight_ventures(self, tmp_path: Path) -> None:
        wiki = _write_strategy_wiki(tmp_path)
        analysis = _make_analysis(
            role="Founding Platform Engineer",
            host_country=None,
            locations=["Europe"],
            career_stream="professional_ic",
            career_level="lead_principal",
            employer_archetype="early_stage_startup",
        )
        decision, _loc, _trk = build_strategy_decision(analysis, wiki)
        assert decision.target_region == "emea"
        assert decision.target_track == "startup-founding-engineer"
        assert decision.concurrent_role_policy == "highlight_ventures"
        assert decision.timeline_policy_status == "dates_preserved_selection_deferred"

    def test_zineps_and_siemens_positioning_briefs_and_strict_prose_conflict(self, tmp_path: Path) -> None:
        wiki = _write_strategy_wiki(tmp_path)
        zineps = _make_analysis(
            role="Head of Software Engineering",
            host_country="Netherlands",
            locations=["Amsterdam, Netherlands"],
            working_schedule="60% coding, 15% architecture, 10% team leadership, 15% strategy",
            career_stream="people_management",
            career_level="manager",
            role_balance="hands_on_manager",
            employer_archetype="scaleup_growth",
        )
        z_dec, _loc, _trk = build_strategy_decision(zineps, wiki)
        assert z_dec.target_track == "engineering-management"
        assert z_dec.positioning_brief is not None
        assert z_dec.positioning_brief.secondary_track == "staff-principal"
        assert any("60% coding" in n for n in z_dec.positioning_brief.remit_notes)
        assert any("--track executive" in w for w in z_dec.warnings)
        assert any("--track staff-principal" in w for w in z_dec.warnings)

        # Siemens (non-hands-on unit lead) gets executive as secondary_track; germany body has STRICTLY prose conflict
        siemens = _make_analysis(
            role="Cloud Unit Lead",
            host_country="Germany",
            locations=["Berlin, Germany"],
            career_stream="people_management",
            career_level="manager",
            role_balance="management_focused",
            employer_archetype="enterprise_corporate",
        )
        s_dec, _loc2, _trk2 = build_strategy_decision(siemens, wiki)
        assert s_dec.positioning_brief is not None
        assert s_dec.positioning_brief.secondary_track == "executive"
        assert s_dec.directives is not None
        assert any("STRICTLY" in c for c in s_dec.directives.policy_conflicts)

    def test_node_strategy_selector_requires_job_analysis_and_honors_overrides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ValueError, match="job_analysis"):
            node_strategy_selector({"job_description": "JD without job_analysis"})

        wiki = _write_strategy_wiki(tmp_path)
        monkeypatch.setattr("generation.strategy_selection.get_wiki_dir", lambda: wiki)
        analysis = _make_analysis(host_country=None, locations=["Netherlands", "Berlin"])

        out: dict[str, Any] = node_strategy_selector(
            {
                "job_analysis": analysis.model_dump(),
                "strategy_override": "nl",
                "track_override": "executive",
            }
        )
        decision = StrategyDecision.model_validate(out["strategy_decision"])
        assert decision.target_region == "netherlands"
        assert decision.region_override_applied is True
        assert decision.target_track == "executive"
        assert decision.track_override_applied is True
        assert out["parallel_venture_policy"] == "primary_focus"
        assert out["pdf_template"] == "templates/nl_modern.css"

    def test_step_1b_requirements_and_eligibility_enrich_positioning_brief_and_exclude_unverified(
        self, tmp_path: Path
    ) -> None:
        wiki = _write_strategy_wiki(tmp_path)
        analysis = _make_analysis(
            role="AI Engineering Lead",
            host_country="Netherlands",
            locations=["Delft, Netherlands"],
            career_stream="professional_ic",
            career_level="lead_principal",
        )
        reqs: list[dict[str, Any]] = [
            {
                "id": "req-1",
                "text": "Take AI or agentic solutions into production with measurable results.",
                "category": "core_technical",
                "stated_requirement_level": "stated_unlabeled",
                "priority": "essential",
                "weight": 1.9,
                "eligible_for_selection": True,
            },
            {
                "id": "req-2",
                "text": "Fabricated unverified essential requirement.",
                "category": "core_technical",
                "stated_requirement_level": "explicit_required",
                "priority": "essential",
                "weight": 2.0,
                "eligible_for_selection": False,
            },
            {
                "id": "req-26",
                "text": "Retail, supply chain, product data, or GS1/knowledge graphs experience.",
                "category": "domain_specialization",
                "stated_requirement_level": "explicit_preferred",
                "priority": "supporting",
                "weight": 0.9,
                "match_logic": "any",
                "alternatives": ["retail", "supply chain", "product data", "GS1 standards"],
                "caveat": None,
                "eligible_for_selection": True,
            },
        ]
        eligs: list[dict[str, Any]] = [
            {
                "id": "elig-1",
                "constraint_type": "work_authorization",
                "stated_requirement_level": "explicit_required",
                "text": "Existing legal right to work in Europe.",
                "source_quote_verified": True,
            },
            {
                "id": "elig-2",
                "constraint_type": "language",
                "stated_requirement_level": "explicit_required",
                "text": "Unverified language gate.",
                "source_quote_verified": False,
            },
        ]

        decision, _loc, _trk = build_strategy_decision(
            analysis, wiki, requirements=reqs, eligibility_constraints=eligs
        )
        assert decision.positioning_brief is not None
        assert len(decision.positioning_brief.job_core_priorities) == 1
        assert "[req-1]" in decision.positioning_brief.job_core_priorities[0]
        assert all("req-2" not in p for p in decision.positioning_brief.job_core_priorities)
        assert len(decision.positioning_brief.job_preferred_differentiators) == 1
        assert "[req-26]" in decision.positioning_brief.job_preferred_differentiators[0]
        assert "retail" in decision.positioning_brief.job_preferred_differentiators[0]
        assert len(decision.positioning_brief.eligibility_gates) == 1
        assert "[elig-1]" in decision.positioning_brief.eligibility_gates[0]
        assert all("elig-2" not in g for g in decision.positioning_brief.eligibility_gates)

    def test_active_retrieval_is_strictly_lossless_for_concurrent_roles(self, tmp_path: Path) -> None:
        exp_dir = tmp_path / "wiki" / "experiences"
        exp_dir.mkdir(parents=True)
        (exp_dir / "corp.md").write_text(
            "---\ntitle: Engineering Manager\norganization: '[[corp]]'\nstart: 2022-01-01\nend: Present\n"
            "employment_type: full_time\n---\n# Corp\n- Delivered platform systems at scale.\n",
            encoding="utf-8",
        )
        (exp_dir / "venture.md").write_text(
            "---\ntitle: Co-Founder & CTO\norganization: '[[venture]]'\nstart: 2020-05-01\nend: Present\n"
            "employment_type: co_founder\n---\n# Venture\n- Built agentic AI platform and knowledge graph.\n",
            encoding="utf-8",
        )
        (exp_dir / "short-contract.md").write_text(
            "---\ntitle: Advisory Architect\norganization: '[[client]]'\nstart: 2023-01-01\nend: 2023-04-01\n"
            "employment_type: contract\n---\n# Client\n- Designed distributed cloud architecture.\n",
            encoding="utf-8",
        )

        loaded = _load_and_resolve_experience_files(
            wiki_dir=tmp_path, org_culture="corporate", parallel_venture_policy="primary_focus"
        )
        names = {item[1] for item in loaded}
        assert names == {"corp.md", "venture.md", "short-contract.md"}
        venture_text = next(item[2] for item in loaded if item[1] == "venture.md")
        assert "start: 2020-05-01" in venture_text
        assert "end: Present" in venture_text
