"""Offline unit tests for Stage 1 Step 3 (StrategyDecision schemas and deterministic strategy_selection)."""

from pathlib import Path
from typing import Any

from pydantic import ValidationError
import pytest

from generation.strategy_selection import (
    build_strategy_decision,
    load_validated_location_strategies,
    load_validated_track_strategies,
    node_strategy_selector,
)
from schemas.analysis_models import JobAnalysis
from schemas.strategy_models import StrategyCandidate, StrategyDecision, StrategyDirectives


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
        "pdf_template: templates/nl_modern.css\n"
        "language_locale: en-GB\n"
        "---\n# Netherlands\n",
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
        "pdf_template: templates/base.css\n"
        "---\n# Germany\n",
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
        "pdf_template: templates/base.css\n"
        "---\n# Global Remote\n",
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
        "pdf_template: templates/emea_tech.css\n"
        "---\n# EMEA\n",
        encoding="utf-8",
    )

    (trk_dir / "general-engineering.md").write_text(
        "---\n"
        "type: strategy-track\n"
        "title: Senior IC Track\n"
        "career_stream: professional_ic\n"
        "career_levels: [entry, mid, senior]\n"
        "seniority_levels: [Senior Software Engineer, Specialist]\n"
        "org_culture: corporate\n"
        "---\n# Senior IC\n",
        encoding="utf-8",
    )
    (trk_dir / "staff-principal.md").write_text(
        "---\n"
        "type: strategy-track\n"
        "title: Staff & Principal Track\n"
        "career_stream: professional_ic\n"
        "career_levels: [lead_principal]\n"
        "seniority_levels: [Staff, Principal, Lead Architect]\n"
        "org_culture: corporate\n"
        "---\n# Staff/Principal\n",
        encoding="utf-8",
    )
    (trk_dir / "startup-founding-engineer.md").write_text(
        "---\n"
        "type: strategy-track\n"
        "title: Startup Founding Builder\n"
        "career_stream: professional_ic\n"
        "career_levels: [senior, lead_principal]\n"
        "seniority_levels: [Founding Engineer, Co-Founder]\n"
        "org_culture: startup\n"
        "---\n# Startup\n",
        encoding="utf-8",
    )
    (trk_dir / "engineering-management.md").write_text(
        "---\n"
        "type: strategy-track\n"
        "title: Engineering Management\n"
        "career_stream: people_management\n"
        "career_levels: [manager, director_vp]\n"
        "seniority_levels: [Engineering Manager, Senior Manager]\n"
        "org_culture: corporate\n"
        "---\n# EM\n",
        encoding="utf-8",
    )
    (trk_dir / "executive.md").write_text(
        "---\n"
        "type: strategy-track\n"
        "title: Executive Track\n"
        "career_stream: executive\n"
        "career_levels: [director_vp, c_level]\n"
        "seniority_levels: [VP, Director, CTO]\n"
        "org_culture: corporate\n"
        "---\n# Exec\n",
        encoding="utf-8",
    )
    return tmp_path


def _make_analysis(
    *,
    role: str = "AI Engineering Lead",
    host_country: str | None = "Netherlands",
    locations: list[str] | None = None,
    work_mode: str = "unspecified",
    career_stream: str = "professional_ic",
    career_level: str = "lead_principal",
    role_balance: str = "hands_on_tech_lead",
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
                "working_schedule": None,
                "stated_responsibilities": ["Deliver platform systems"],
            },
            "inferred": {
                "persona": "Experienced engineering leader.",
                "career_stream": career_stream,
                "career_level": career_level,
                "leadership": {
                    "has_direct_reports": "not_stated",
                    "role_balance": role_balance,
                    "people_management_signals": [],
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

    def test_decision_rejects_venture_policy_when_track_unresolved(self) -> None:
        with pytest.raises(ValidationError, match="Venture and timeline"):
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
                parallel_venture_policy="strict_single_timeline",
                parallel_venture_rule_id="V3",
                parallel_venture_reason="Should fail",
                timeline_policy_status="legacy_clamping_active",
                adr0012_timeline_compliance_note="Deferred.",
                directives=None,
            )


class TestStrategySelectionRules:
    """Verify L0-L3, T0-T3, V1-V3, declared vs effective directives, and fail-fast errors."""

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

    def test_resolves_netherlands_and_staff_principal_without_startup_collision(self, tmp_path: Path) -> None:
        wiki = _write_strategy_wiki(tmp_path)
        analysis = _make_analysis(
            role="AI Engineering Lead",
            host_country="Netherlands",
            locations=["Delft, Netherlands"],
            career_stream="professional_ic",
            career_level="lead_principal",
            employer_archetype="enterprise_corporate",
        )
        decision, _loc, _trk = build_strategy_decision(analysis, wiki)
        assert decision.location_status == "resolved"
        assert decision.target_region == "netherlands"
        assert decision.region_rule_id == "L1_host_country_specific"
        assert decision.track_status == "resolved"
        assert decision.target_track == "staff-principal"
        assert decision.track_rule_id == "T2_stream_and_level"
        assert decision.parallel_venture_policy == "strict_single_timeline"
        assert decision.timeline_policy_status == "legacy_clamping_active"
        assert isinstance(decision.directives, StrategyDirectives)
        assert decision.directives.declared["max_pages"] == 3
        assert decision.directives.effective_origins["max_pages"] == "declared_frontmatter"
        assert decision.directives.effective_origins["section_order"] == "legacy_parser_default"

    def test_goodhabitz_multi_country_tie_returns_needs_selection_with_matched_candidates(self, tmp_path: Path) -> None:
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
        assert decision.target_region is None
        assert loc is None
        assert decision.region_rule_id == "L2_locations_tie"
        assert {c.slug for c in decision.region_candidates} == {"netherlands", "germany"}
        assert all(c.match_kind == "matched_candidate" and c.fit_reason for c in decision.region_candidates)
        assert decision.track_status == "resolved"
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
        assert decision.region_rule_id == "L_unmatched_requires_selection"
        assert all(c.match_kind == "available_option" and c.fit_reason is None for c in decision.region_candidates)
        assert decision.track_status == "needs_selection"
        assert decision.track_rule_id == "T_unmatched_requires_selection"
        assert all(c.match_kind == "available_option" and c.fit_reason is None for c in decision.track_candidates)
        assert decision.parallel_venture_policy is None
        assert decision.timeline_policy_status is None
        assert decision.directives is None

    def test_early_stage_startup_resolves_startup_track_and_highlight_entrepreneurial(self, tmp_path: Path) -> None:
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
        assert decision.region_rule_id == "L3_broad_region_explicit_match"
        assert decision.target_track == "startup-founding-engineer"
        assert decision.track_rule_id == "T1_startup_archetype"
        assert decision.parallel_venture_policy == "highlight_entrepreneurial"
        assert decision.timeline_policy_status == "parallel_ventures_highlighted"

    def test_senior_title_and_hands_on_manager_emit_advisory_warnings(self, tmp_path: Path) -> None:
        wiki = _write_strategy_wiki(tmp_path)
        analysis = _make_analysis(
            role="Head of Software Engineering",
            host_country="Netherlands",
            locations=["Amsterdam, Netherlands"],
            career_stream="people_management",
            career_level="manager",
            role_balance="hands_on_manager",
            employer_archetype="scaleup_growth",
        )
        decision, _loc, _trk = build_strategy_decision(analysis, wiki)
        assert decision.target_track == "engineering-management"
        assert any("--track executive" in w for w in decision.warnings)
        assert any("--track staff-principal" in w for w in decision.warnings)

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
        assert out["target_region"] == "netherlands"
        assert out["target_track"] == "executive"
        assert out["pdf_template"] == "templates/nl_modern.css"
