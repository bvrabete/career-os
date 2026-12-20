"""Unit and integration tests for Coverage-Aware Evidence Selection."""

from unittest.mock import patch
import pytest

from generation.claim_validation import validate_selected_evidence_catalog
from generation.evidence_mapping import (
    assign_redundancy_groups,
    compute_requirement_supports,
    extract_candidate_evidence_items,
    parse_asset_entry_to_dict,
)
from generation.evidence_selection import calculate_marginal_utility, optimize_evidence_selection
from generation.selection_nodes import _build_tailored_long_draft, node_evidence_selector, node_requirement_mapper
from generation.state import (
    CVPipelineState,
    EarlierCareerPolicy,
    EvidenceItem,
    JobRequirement,
    RegionalStrategy,
    RequirementSupport,
    SelectionConfig,
)


class TestEvidenceSelection:

    def setup_method(self):
        self.config = SelectionConfig(
            target_page_budget=2,
            content_budget_words=200,
            alpha_marginal_coverage=0.50,
            beta_evidence_quality=0.30,
            gamma_role_calibration=0.20,
            redundancy_penalty_multiplier=0.60,
        )

        self.reqs = [
            JobRequirement(
                id="req-1",
                text="Architect AWS cloud infrastructure using Terraform and Kubernetes",
                category="system_architecture",
                priority="essential",
                weight=1.5,
                keywords=["AWS", "Terraform", "Kubernetes", "Cloud"],
            ),
            JobRequirement(
                id="req-2",
                text="Lead cross-functional engineering teams in agile environment",
                category="leadership_management",
                priority="important",
                weight=1.0,
                keywords=["Lead", "Managed", "Agile", "Team"],
            ),
        ]

    def test_evidence_normalization_and_support(self):
        exp_data = [
            {
                "title": "Principal Architect",
                "score": 0.9,
                "achievements": [
                    "Architected AWS multi-region cloud platform using Terraform and Kubernetes.",
                    "Led engineering team of 15 developers in agile sprints.",
                ],
            }
        ]
        items = extract_candidate_evidence_items(experiences_raw=exp_data)
        assert len(items) == 2
        assert items[0].source_type == "experience"

        compute_requirement_supports(self.reqs, items)
        assign_redundancy_groups(items)

        assert len(items[0].supports) > 0
        assert items[0].supports[0].requirement_id == "req-1"
        assert items[0].redundancy_group == "cloud_aws"

    def test_marginal_utility_diminishing_returns(self):
        item1 = EvidenceItem(
            id="item-1",
            source_ref="exp:1",
            source_type="experience",
            role_or_project="Role 1",
            text="Architected AWS multi-region cloud platform using Terraform and Kubernetes.",
            existing_role_score=0.9,
            impact_assessment=0.8,
            estimated_words=20,
            supports=[
                RequirementSupport(
                    requirement_id="req-1",
                    relevance_score=0.9,
                    support_strength="primary",
                )
            ],
            redundancy_group="cloud_aws",
        )

        coverage_counts = {"req-1": 0}
        group_counts: dict[str, int] = {}

        # First selection utility
        u1 = calculate_marginal_utility(item1, self.reqs, coverage_counts, group_counts, self.config)
        assert u1 > 0.5

        # After selecting req-1 once, utility should diminish
        coverage_counts["req-1"] = 1
        group_counts["cloud_aws"] = 1

        u2 = calculate_marginal_utility(item1, self.reqs, coverage_counts, group_counts, self.config)
        assert u2 < u1

    def test_greedy_knapsack_optimization(self):
        item1 = EvidenceItem(
            id="item-1",
            source_ref="exp:1",
            source_type="experience",
            role_or_project="Role 1",
            text="Architected AWS cloud infrastructure using Terraform and Kubernetes.",
            existing_role_score=0.9,
            impact_assessment=0.8,
            estimated_words=20,
            supports=[
                RequirementSupport(requirement_id="req-1", relevance_score=0.9, support_strength="primary")
            ],
            redundancy_group="cloud_aws",
        )
        item2 = EvidenceItem(
            id="item-2",
            source_ref="exp:2",
            source_type="experience",
            role_or_project="Role 1",
            text="Led team of 15 developers across agile sprints and delivered roadmap on time.",
            existing_role_score=0.8,
            impact_assessment=0.7,
            estimated_words=20,
            supports=[
                RequirementSupport(requirement_id="req-2", relevance_score=0.85, support_strength="primary")
            ],
            redundancy_group="leadership_team",
        )

        manifest = optimize_evidence_selection(self.reqs, [item1, item2], self.config)
        assert len(manifest.selected_evidence) == 2
        assert manifest.coverage_summary["total_coverage"] == 1.0
        assert manifest.coverage_summary["essential_coverage"] == 1.0

    def test_selection_nodes_state_flow(self):
        state: CVPipelineState = {
            "job_description": "We are seeking a Lead Cloud Architect with AWS, Terraform, and Agile experience.",
            "target_persona": "Executive Architect",
            "selected_entries": [
                "Architected AWS cloud platform with Terraform.",
                "Managed engineering team of 10 developers in agile environment.",
            ],
        }

        with (
            patch("generation.selection_nodes.extract_requirements_from_jd", return_value=self.reqs),
            patch("generation.selection_nodes.get_model_for_step", return_value=object()),
            patch(
                "generation.selection_nodes.map_roles_to_requirements",
                side_effect=lambda _llm, reqs, cands, _cat: compute_requirement_supports(reqs, cands),
            ),
        ):
            res_mapper = node_requirement_mapper(state)
        assert "requirements" in res_mapper
        assert "candidate_evidence" in res_mapper

        state["requirements"] = res_mapper.get("requirements")  # type: ignore[typeddict-item]
        state["candidate_evidence"] = res_mapper.get("candidate_evidence")  # type: ignore[typeddict-item]
        res_selector = node_evidence_selector(state)
        assert "selection_manifest" in res_selector
        manifest = res_selector["selection_manifest"]
        assert len(manifest["selected_evidence"]) > 0

    def test_optimize_evidence_selection_enforces_per_role_bullet_caps(self):
        role1_items = [
            EvidenceItem(
                id=f"ev_r1_{i}",
                source_ref=f"wiki/experiences/northstar-role#achievement-{i}",
                source_type="experience",
                role_or_project="Senior Engineering Manager at Northstar Systems",
                text=f"Delivered cloud Kubernetes architecture milestone {i} with AWS and Terraform.",
                existing_role_score=0.9,
                impact_assessment=0.9,
                estimated_words=15,
                supports=[RequirementSupport(requirement_id="req-1", relevance_score=0.9, support_strength="primary")],
                redundancy_group=f"group_{i}",
            )
            for i in range(9)
        ]
        role2_items = [
            EvidenceItem(
                id=f"ev_r2_{i}",
                source_ref=f"wiki/experiences/vertex-role#achievement-{i}",
                source_type="experience",
                role_or_project="Head of Engineering at Vertex Labs",
                text=f"Managed engineering team milestone {i} with agile delivery.",
                existing_role_score=0.8,
                impact_assessment=0.8,
                estimated_words=15,
                supports=[RequirementSupport(requirement_id="req-2", relevance_score=0.85, support_strength="primary")],
                redundancy_group=f"group_r2_{i}",
            )
            for i in range(6)
        ]
        config = SelectionConfig(
            target_page_budget=3,
            content_budget_words=1150,
            max_bullets_primary_role=6,
            max_bullets_secondary_role=4,
        )
        manifest = optimize_evidence_selection(self.reqs, role1_items + role2_items, config)
        r1_selected = [i for i in manifest.selected_evidence if "northstar-role" in i.source_ref]
        r2_selected = [i for i in manifest.selected_evidence if "vertex-role" in i.source_ref]
        assert len(r1_selected) <= 6
        assert len(r2_selected) <= 4

    def test_evidence_selector_retains_recent_role_for_timeline_continuity(self):
        recent_entry_1 = (
            "--- CAREER ENTRY: northstar-role.md | START_DATE: 2024-04-01 ---\n"
            "---\n"
            "title: Senior Engineering Manager at Northstar Systems\n"
            "organization: Northstar Systems\n"
            "location: Rotterdam, Netherlands\n"
            "start: 2024-04-01\n"
            "end: Present\n"
            "---\n"
            "## Achievements\n"
            "- Architected AWS cloud platform with Terraform and Kubernetes.\n"
        )
        recent_entry_2 = (
            "--- CAREER ENTRY: brightloop-cto.md | START_DATE: 2017-07-01 ---\n"
            "---\n"
            "title: Co-Founder and CTO at BrightLoop\n"
            "organization: BrightLoop\n"
            "location: Utrecht, Netherlands\n"
            "start: 2017-07-01\n"
            "end: 2019-01-30\n"
            "---\n"
            "## Achievements\n"
            "- Built mobile marketplace backend from scratch for consumer launch.\n"
        )
        state: CVPipelineState = {
            "job_description": "We need an AWS and Terraform leader.",
            "target_persona": "Engineering Manager",
            "selected_entries": [recent_entry_1, recent_entry_2],
        }
        with (
            patch("generation.selection_nodes.extract_requirements_from_jd", return_value=self.reqs[:1]),
            patch("generation.selection_nodes.get_model_for_step", return_value=object()),
            patch(
                "generation.selection_nodes.map_roles_to_requirements",
                side_effect=lambda _llm, reqs, cands, _cat: compute_requirement_supports(
                    reqs, [c for c in cands if "northstar-role" in c.source_ref]
                ),
            ),
        ):
            res_mapper = node_requirement_mapper(state)

        state["requirements"] = res_mapper["requirements"]  # type: ignore[typeddict-item]
        state["candidate_evidence"] = res_mapper["candidate_evidence"]  # type: ignore[typeddict-item]
        res_selector = node_evidence_selector(state)
        selected_refs = [i["source_ref"] for i in res_selector["selection_manifest"]["selected_evidence"]]
        assert any("brightloop-cto" in ref for ref in selected_refs)

    def test_parse_asset_entry_to_dict_uses_link_or_url_when_sources_missing(self):
        patent_entry = (
            "--- PATENT ENTRY: patent-us-0000001-a1.md (KEYWORD RELEVANCE SCORE: 10) ---\n"
            "---\n"
            "type: patent\n"
            "title: Synthetic Telemetry System\n"
            "id: US-0000001-A1\n"
            "link: https://patents.google.com/patent/US0000001A1/en\n"
            "---\n"
            "Telemetry monitoring patent.\n"
            "--- END PATENT ENTRY ---\n"
        )
        parsed_patent = parse_asset_entry_to_dict(patent_entry, "patent")
        assert parsed_patent["sources"] == ["https://patents.google.com/patent/US0000001A1/en"]

        project_entry = (
            "--- PROJECT ENTRY: sample-oss.md (KEYWORD RELEVANCE SCORE: 10) ---\n"
            "---\n"
            "type: project\n"
            "title: Sample Open Source Tool\n"
            "url: https://github.com/example/sample-oss\n"
            "---\n"
            "Open source CLI tool.\n"
            "--- END PROJECT ENTRY ---\n"
        )
        parsed_project = parse_asset_entry_to_dict(project_entry, "project")
        assert parsed_project["sources"] == ["https://github.com/example/sample-oss"]

    def test_validate_selected_evidence_catalog_allows_non_experience_wiki_ref(self):
        valid_catalog = [
            {
                "id": "ev_exp_1",
                "source_type": "experience",
                "source_ref": "wiki/experiences/northstar-role#achievement-1",
                "source_files": ["resume.pdf"],
            },
            {
                "id": "ev_proj_1",
                "source_type": "project",
                "source_ref": "wiki/projects/sample-oss.md",
                "source_files": [],
            },
        ]
        ids = validate_selected_evidence_catalog(valid_catalog)
        assert ids == {"ev_exp_1", "ev_proj_1"}

        bad_exp_catalog = [
            {
                "id": "ev_exp_missing",
                "source_type": "experience",
                "source_ref": "wiki/experiences/northstar-role#achievement-2",
                "source_files": [],
            }
        ]
        with pytest.raises(ValueError, match="missing its wiki reference or raw source file"):
            validate_selected_evidence_catalog(bad_exp_catalog)

    def test_build_tailored_long_draft_marks_old_non_anchor_roles(self):
        old_short_entry = (
            "--- CAREER ENTRY: legacy-corp.md | START_DATE: 1998-04-01 ---\n"
            "---\n"
            "title: Software Engineer at Legacy Corp\n"
            "organization: Legacy Corp\n"
            "location: Rotterdam, Netherlands\n"
            "start: 1998-04-01\n"
            "end: 2000-04-30\n"
            "---\n"
            "## Achievements\n"
            "- Built C++ modules.\n"
        )
        old_anchor_entry = (
            "--- CAREER ENTRY: anchor-corp.md | START_DATE: 2007-09-01 ---\n"
            "---\n"
            "title: Lead Engineer at Anchor Corp\n"
            "organization: Anchor Corp\n"
            "location: Utrecht, Netherlands\n"
            "start: 2007-09-01\n"
            "end: 2017-07-01\n"
            "---\n"
            "## Achievements\n"
            "- Led kernel driver architecture.\n"
        )
        state: CVPipelineState = {
            "target_persona": "Backend Engineer",
            "selected_entries": [old_short_entry, old_anchor_entry],
            "strategy_metadata": RegionalStrategy(
                max_pages=3,
                earlier_career_policy=EarlierCareerPolicy(cutoff_years_since_end=15, anchor_tenure_min_years=5),
            ),
        }
        selected = [
            EvidenceItem(
                id="ev_old_short",
                source_ref="wiki/experiences/legacy-corp#achievement-1",
                source_files=["cv.pdf"],
                source_type="experience",
                role_or_project="Software Engineer at Legacy Corp",
                text="Built C++ modules.",
                supports=[RequirementSupport(requirement_id="req-1", relevance_score=0.7)],
            ),
            EvidenceItem(
                id="ev_old_anchor",
                source_ref="wiki/experiences/anchor-corp#achievement-1",
                source_files=["cv.pdf"],
                source_type="experience",
                role_or_project="Lead Engineer at Anchor Corp",
                text="Led kernel driver architecture.",
                supports=[RequirementSupport(requirement_id="req-1", relevance_score=0.8)],
            ),
        ]
        long_draft = _build_tailored_long_draft(state, selected)
        by_slug = {r["role_slug"]: r for r in long_draft["synthesized_roles"]}
        assert by_slug["legacy-corp"]["is_old_role"] is True
        assert by_slug["anchor-corp"]["is_old_role"] is False

    def test_professional_ic_calibration_prefers_hands_on_over_funding_pitch(self):
        funding_item = EvidenceItem(
            id="ev_funding",
            source_ref="wiki/experiences/northstar-role#achievement-1",
            source_files=["cv.pdf"],
            source_type="experience",
            role_or_project="Senior Engineering Manager at Northstar Systems",
            text="Presented C-level analysis and secured EUR 2,000,000 in executive capital funding for modernization.",
            existing_role_score=0.8,
            impact_assessment=0.9,
            estimated_words=15,
            supports=[RequirementSupport(requirement_id="req-1", relevance_score=0.8)],
            redundancy_group="g1",
        )
        hands_on_item = EvidenceItem(
            id="ev_dlq",
            source_ref="wiki/experiences/northstar-role#achievement-2",
            source_files=["cv.pdf"],
            source_type="experience",
            role_or_project="Senior Engineering Manager at Northstar Systems",
            text="Built asynchronous Kafka producer and background worker with exponential backoff retries and dead-letter queue.",
            existing_role_score=0.8,
            impact_assessment=0.9,
            estimated_words=15,
            supports=[RequirementSupport(requirement_id="req-1", relevance_score=0.8)],
            redundancy_group="g2",
        )
        state: CVPipelineState = {
            "career_stream": "professional_ic",
            "requirements": [self.reqs[0].model_dump()],
            "candidate_evidence": [funding_item.model_dump(), hands_on_item.model_dump()],
            "selected_entries": [],
            "strategy_metadata": RegionalStrategy(max_pages=1),
        }
        res = node_evidence_selector(state)
        selected_ids = [item["id"] for item in res["selection_manifest"]["selected_evidence"]]
        assert selected_ids[0] == "ev_dlq"
