"""Offline unit tests for Stage 2A single-role evidence assessment (Milestone 4A)."""

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_openai import ChatOpenAI
import pytest
import yaml

from generation.formatting import invoke_structured_llm
from generation.role_assessment import (
    assess_single_role,
    build_prompt_ref_maps,
    format_role_assessment_prompt,
    validate_role_assessment_output,
)
from generation.role_assessment_bundle import (
    build_role_assessment_bundle,
    copy_bundle_source_snapshots,
    resolve_passage_from_snapshot,
)
from generation.state import JobRequirement
from schemas.assessment_models import (
    EvidenceAssessmentLink,
    LLMEvidenceAssessmentLink,
    LLMRoleAssessmentOutput,
    LLMRoleRequirementAssessment,
    RequirementClauseCoverage,
    RoleAssessmentOutput,
    RoleRequirementAssessment,
)
from schemas.wiki_input_models import compute_markdown_body_sha256
from tools.stage2_role_review import run_stage2_role_assessment


def _write_raw(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_md(path: Path, frontmatter: dict[str, Any], body: str) -> Path:
    fm_yaml = yaml.safe_dump(frontmatter, sort_keys=False).strip()
    return _write_raw(path, f"---\n{fm_yaml}\n---\n\n{body.lstrip()}")


def _seed_synthetic_wiki(wiki_dir: Path) -> None:
    """Create a valid multi-asset role bundle plus an unrelated invalid role to test isolation."""
    _write_md(
        wiki_dir / "wiki" / "experiences" / "acme-lead.md",
        {
            "type": "experience",
            "title": "Lead Platform Engineer at Acme",
            "organization": "[[acme]]",
            "location": "Dublin, Ireland",
            "dates": {"start": "2020-01-01", "end": "2024-01-01"},
            "employment_type": "Permanent",
            "skills": ["python", "kubernetes", "retail"],
            "case_studies": ["[[acme-mixed-study]]", "[[acme-system-ref]]", "[[acme-unknown-study]]"],
            "projects": ["[[acme-cross-proj]]"],
            "patents": [],
            "publications": [],
            "sources": ["cv-2025.pdf"],
        },
        (
            "# Lead Platform Engineer at Acme\n\n"
            "## Context\nLed retail automation architecture for European supermarket accounts.\n\n"
            "## Narrative & Reflections\nPersonal reflections excluded from factual evidence.\n\n"
            "## Achievements\n\n"
            "### Platform Delivery\n"
            "- Automated Kubernetes deployments across production clusters.\n\n"
            "### Duplicate Section\n"
            "#### Subheading\n"
            "- Automated Kubernetes deployments across production clusters.\n"
            "### Nested Duplicate\n"
            "#### Subheading\n"
            "- Built real-time telemetry ingestion in Python.\n"
        ),
    )

    _write_md(
        wiki_dir / "wiki" / "case-studies" / "acme-mixed-study.md",
        {
            "type": "case_study",
            "title": "Acme Mixed Delivery Study",
            "organization": "[[acme]]",
            "related_experience": "[[acme-lead]]",
            "dates": {"start": "2021-01-01", "end": "2023-12-01"},
            "contribution_dates": {"start": "2021-01-01", "end": "2023-12-01"},
            "delivery_status": "mixed",
            "status_notes": "Core API delivered; analytics dashboard in progress.",
            "candidate_attribution": "shared_contributor",
            "skills": ["python", "kubernetes"],
            "sources": ["mixed-study.md"],
        },
        (
            "# Acme Mixed Delivery Study\n\n"
            "## Context & System Overview\nRetail platform serving partner stores.\n\n"
            "## Candidate Contributions\n"
            "- [status: delivered] [attribution: candidate_personal] Authored Python ingestion service.\n"
            "- [status: in_progress] [attribution: shared_or_team] Collaborated on store dashboard rollout.\n"
            "- [status: delivered] [attribution: partner_or_external] Partner squad delivered POS adapter.\n\n"
            "## Quantified Impact & Results\n"
            "- [status: delivered] Reduced ingestion latency by 40%.\n\n"
            "## Team, Partner & Limitations\nExternal partner owned POS adapter code.\n"
        ),
    )

    # Folded & quoted YAML context_card to test exact raw-span resolution!
    sys_body = "# Acme System Reference\n\n## Context & System Overview\nEnterprise Apigee and Kafka topology.\n"
    sys_hash = compute_markdown_body_sha256(sys_body)
    _write_raw(
        wiki_dir / "wiki" / "case-studies" / "acme-system-ref.md",
        (
            "---\n"
            "type: case_study\n"
            'title: "Acme System Reference"\n'
            'organization: "[[acme]]"\n'
            'related_experience: "[[acme-lead]]"\n'
            "dates:\n"
            '  start: "2021-01-01"\n'
            '  end: "2023-01-01"\n'
            'delivery_status: "delivered"\n'
            'candidate_attribution: "system_context_only"\n'
            "context_card:\n"
            "  summary: >-\n"
            "    Enterprise Apigee X gateway and Kafka event backbone\n"
            "    spanning retail and partner integrations.\n"
            '  domains: ["enterprise-retail", "api-gateway"]\n'
            '  key_systems: ["Apigee X", "Kafka"]\n'
            "  scale_metrics: []\n"
            '  limitations: ["System architecture reference only."]\n'
            f'  body_sha256: "{sys_hash}"\n'
            'skills: ["apigee", "kafka"]\n'
            'sources: ["system-ref.md"]\n'
            "---\n\n"
            + sys_body
        ),
    )

    _write_md(
        wiki_dir / "wiki" / "case-studies" / "acme-unknown-study.md",
        {
            "type": "case_study",
            "title": "Acme Unknown Ownership Study",
            "organization": "[[acme]]",
            "related_experience": "[[acme-lead]]",
            "dates": {"start": "2021-01-01", "end": "2022-01-01"},
            "delivery_status": "unknown",
            "status_notes": "Source deck lacks completion record.",
            "candidate_attribution": "unknown",
            "attribution_notes": "Deck lists team output without individual author credit.",
            "skills": ["cloud"],
            "sources": ["deck.pdf"],
        },
        (
            "# Acme Unknown Ownership Study\n\n"
            "## Context & System Overview\nArchived architecture overview.\n\n"
            "## Team, Partner & Limitations\nIndividual ownership not recorded.\n"
        ),
    )

    _write_md(
        wiki_dir / "wiki" / "experiences" / "beta-cto.md",
        {
            "type": "experience",
            "title": "CTO at Beta",
            "organization": "[[beta]]",
            "dates": {"start": "2024-02-01", "end": "Present"},
            "employment_type": "Startup / Co-Founder",
            "projects": ["[[acme-cross-proj]]"],
            "sources": ["cv-2025.pdf"],
        },
        "# CTO at Beta\n\n## Context\nStartup role.\n",
    )

    _write_md(
        wiki_dir / "wiki" / "projects" / "acme-cross-proj.md",
        {
            "type": "project",
            "title": "Cross Tenure Project",
            "project_nature": "enterprise_initiative",
            "status": "active",
            "tenures": ["[[acme-lead]]", "[[beta-cto]]"],
            "dates": {"start": "2021-01-01", "end": "Present"},
            "tenure_scopes": [
                {
                    "experience": "[[acme-lead]]",
                    "contribution_dates": {"start": "2021-06-01", "end": "2023-12-01"},
                    "candidate_attribution": "lead_or_architect",
                    "summary": "Architected core platform at Acme.",
                },
                {
                    "experience": "[[beta-cto]]",
                    "contribution_dates": None,
                    "candidate_attribution": "primary_author",
                    "summary": "Commercial expansion at Beta.",
                },
            ],
            "sources": ["proj.md"],
        },
        (
            "# Cross Tenure Project\n\n"
            "## Overview [tenure: shared]\nMulti-tenure platform transitioning from Acme to Beta.\n\n"
            "### Acme Phase [tenure: acme-lead]\n- Built initial retail edge SDK at Acme.\n\n"
            "### Beta Phase [tenure: beta-cto]\n- Expanded cloud backend across multi-cloud clusters at Beta.\n"
        ),
    )

    # Deliberately broken UNRELATED role to confirm role-bundle pre-flight isolation!
    _write_md(
        wiki_dir / "wiki" / "experiences" / "unrelated-broken-role.md",
        {
            "type": "experience",
            "title": "Broken Role",
            "organization": "[[broken]]",
            "dates": {"start": "2018-01-01", "end": "2019-01-01"},
            "case_studies": ["[[nonexistent-study]]"],
            "sources": ["cv.pdf"],
        },
        "# Broken Role\n",
    )


def _write_pinned_step1b(path: Path) -> Path:
    payload = {
        "job_description": "Need Python & Kubernetes plus retail or GS1 experience, and Rust kernel work.",
        "target_role": "AI Platform Lead",
        "target_employer_name": "Example Retail Co",
        "job_family": "Platform Engineering",
        "industry_domain": "Retail",
        "career_stream": "professional_ic",
        "career_level": "lead_principal",
        "target_persona": "Hands-on platform lead.",
        "requirements": [
            {
                "id": "req-1",
                "text": "Build Python telemetry services and Kubernetes platforms.",
                "category": "core_technical",
                "stated_requirement_level": "explicit_required",
                "priority": "essential",
                "weight": 1.4,
                "match_logic": "all",
                "alternatives": [],
                "source_text": "Python & Kubernetes",
                "eligible_for_selection": True,
            },
            {
                "id": "req-2",
                "text": "Experience in retail or GS1 standards.",
                "category": "domain_specialization",
                "stated_requirement_level": "explicit_preferred",
                "priority": "supporting",
                "weight": 0.9,
                "match_logic": "any",
                "alternatives": ["retail", "GS1 standards"],
                "source_text": "retail or GS1 experience",
                "eligible_for_selection": True,
            },
            {
                "id": "req-3",
                "text": "Production Rust kernel engineering.",
                "category": "core_technical",
                "stated_requirement_level": "explicit_required",
                "priority": "important",
                "weight": 1.1,
                "match_logic": "all",
                "alternatives": [],
                "source_text": "Rust kernel work",
                "eligible_for_selection": True,
            },
        ],
    }
    return _write_raw(path, json.dumps(payload, indent=2))


class _FakeStructuredLLM:
    """Controlled offline test double implementing with_structured_output."""

    def __init__(self, response: LLMRoleAssessmentOutput | Exception) -> None:
        self._response = response

    def with_structured_output(self, _schema: Any, **_kwargs: Any) -> "_FakeStructuredLLM":
        return self

    def invoke(self, _messages: Any) -> LLMRoleAssessmentOutput:
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


class TestRoleAssessmentBundleAndValidation:
    """Tests for pre-flight isolation, snapshot resolution, handoff invariants, and feasibility telemetry."""

    def test_bundle_preserves_context_inline_tags_folded_yaml_card_and_unique_duplicate_spans(
        self, tmp_path: Path
    ) -> None:
        _seed_synthetic_wiki(tmp_path)

        # Clean role succeeds despite unrelated-broken-role existing in the same vault!
        bundle = build_role_assessment_bundle(tmp_path, "acme-lead")
        assert len(bundle.context_passages) == 1
        assert "supermarket accounts" in bundle.context_passages[0].verbatim_text
        assert bundle.excluded_narrative_sections == ["## Narrative & Reflections"]

        # Duplicate bullet text across different sections gets distinct passage_ids & exact spans
        dup_passages = [
            p for p in bundle.achievement_passages if "Automated Kubernetes deployments" in p.verbatim_text
        ]
        assert len(dup_passages) == 2
        assert dup_passages[0].passage_id != dup_passages[1].passage_id
        assert dup_passages[0].start_char != dup_passages[1].start_char
        assert dup_passages[0].section_path != dup_passages[1].section_path

        # system_context_only loaded at context_card_only by default; full_text when expanded
        sys_asset = next(a for a in bundle.linked_assets if a.slug == "acme-system-ref")
        assert sys_asset.inspection_depth == "context_card_only"
        assert sys_asset.passages[0].parsed_context_card is not None
        assert "summary: >-" in sys_asset.passages[0].verbatim_text

        expanded = build_role_assessment_bundle(tmp_path, "acme-lead", expand_assets=["acme-system-ref"])
        sys_expanded = next(a for a in expanded.linked_assets if a.slug == "acme-system-ref")
        assert sys_expanded.inspection_depth == "full_text"

        # Multi-tenure project passages carry authoritative role_membership
        cross_asset = next(a for a in bundle.linked_assets if a.slug == "acme-cross-proj")
        memberships = {p.verbatim_text.strip(): p.role_membership for p in cross_asset.passages}
        assert memberships["Multi-tenure platform transitioning from Acme to Beta."] == "cross_tenure_shared"
        assert memberships["- Built initial retail edge SDK at Acme."] == "current_role"
        assert memberships["- Expanded cloud backend across multi-cloud clusters at Beta."] == "other_role"

        # Prompt uses XML <passage id="P001" ...>...</passage> delimiters with role_membership
        prompt_text = format_role_assessment_prompt({"target_role": "Lead"}, [], bundle)
        assert '<passage id="P001"' in prompt_text
        assert 'role_membership="other_role"' in prompt_text
        assert "</passage>" in prompt_text

        # Copy snapshots & confirm EVERY passage (including folded YAML context_card!) resolves verbatim
        run_dir = tmp_path / "run_snap"
        run_dir.mkdir()
        hashes = copy_bundle_source_snapshots(tmp_path, bundle, run_dir)
        assert "wiki/case-studies/acme-system-ref.md" in hashes
        for passage in bundle.all_passages():
            assert resolve_passage_from_snapshot(run_dir, passage) == passage.verbatim_text

        # Pre-flight fails fast on the broken role
        with pytest.raises(ValueError, match="failed pre-flight kb-validate"):
            build_role_assessment_bundle(tmp_path, "unrelated-broken-role")

    def test_handoff_validator_enforces_decoupled_support_guards_and_shared_team_rules(
        self, tmp_path: Path
    ) -> None:
        _seed_synthetic_wiki(tmp_path)
        bundle = build_role_assessment_bundle(tmp_path, "acme-lead")
        reqs = [
            JobRequirement(id="req-1", text="Python & K8s", match_logic="all", alternatives=[]),
            JobRequirement(id="req-2", text="Retail or GS1", match_logic="any", alternatives=["retail", "GS1 standards"]),
            JobRequirement(id="req-3", text="Rust kernel", match_logic="all", alternatives=[]),
        ]

        ctx_p = bundle.context_passages[0]
        ach_k8s = bundle.achievement_passages[0]
        ach_py = bundle.achievement_passages[-1]
        mixed_asset = next(a for a in bundle.linked_assets if a.slug == "acme-mixed-study")
        shared_p = next(p for p in mixed_asset.passages if p.passage_attribution == "shared_or_team")
        partner_p = next(p for p in mixed_asset.passages if p.passage_attribution == "partner_or_external")
        sys_p = next(a for a in bundle.linked_assets if a.slug == "acme-system-ref").passages[0]
        unk_p = next(a for a in bundle.linked_assets if a.slug == "acme-unknown-study").passages[0]
        cross_asset = next(a for a in bundle.linked_assets if a.slug == "acme-cross-proj")
        other_role_p = next(p for p in cross_asset.passages if p.role_membership == "other_role")
        shared_tenure_p = next(p for p in cross_asset.passages if p.role_membership == "cross_tenure_shared")

        # Valid decoupled output: two partial links jointly yielding direct; shared_or_team with contribution=None;
        # unsupported with non-empty context_evidence (including other_role context); valid drilldown asset
        valid_output = RoleAssessmentOutput(
            role_slug="acme-lead",
            requirement_assessments=[
                RoleRequirementAssessment(
                    requirement_id="req-1",
                    overall_match_type="direct",
                    matched_alternatives=[],
                    clause_assessments=[
                        RequirementClauseCoverage(
                            clause="Build Python telemetry services",
                            required_for_direct=True,
                            status="established",
                            notes=None,
                        ),
                        RequirementClauseCoverage(
                            clause="Kubernetes platform automation",
                            required_for_direct=True,
                            status="established",
                            notes=None,
                        ),
                    ],
                    supporting_evidence=[
                        EvidenceAssessmentLink(
                            passage_id=ach_k8s.passage_id,
                            source_ref=ach_k8s.source_ref,
                            quoted_excerpt="Automated Kubernetes deployments across production clusters",
                            evidence_role="candidate_action",
                            attribution_status="candidate_personal",
                            passage_support_type="partial",
                            matched_alternatives=[],
                            candidate_contribution="Automated Kubernetes deployments.",
                            supported_scope="Kubernetes part of compound requirement.",
                            attribution_or_status_notes=None,
                        ),
                        EvidenceAssessmentLink(
                            passage_id=ach_py.passage_id,
                            source_ref=ach_py.source_ref,
                            quoted_excerpt="Built real-time telemetry ingestion in Python",
                            evidence_role="candidate_action",
                            attribution_status="candidate_personal",
                            passage_support_type="partial",
                            matched_alternatives=[],
                            candidate_contribution="Built Python telemetry ingestion.",
                            supported_scope="Python part of compound requirement.",
                            attribution_or_status_notes=None,
                        ),
                    ],
                    context_evidence=[
                        EvidenceAssessmentLink(
                            passage_id=other_role_p.passage_id,
                            source_ref=other_role_p.source_ref,
                            quoted_excerpt="Expanded cloud backend across multi-cloud clusters at Beta",
                            evidence_role="contextual_evidence",
                            attribution_status="not_applicable",
                            passage_support_type="contextual",
                            matched_alternatives=[],
                            candidate_contribution=None,
                            supported_scope="Subsequent Beta phase context (not credited to Acme tenure).",
                            attribution_or_status_notes="Other-role context only.",
                        )
                    ],
                    assessment_summary="Two partial passages jointly satisfy both Python and Kubernetes.",
                    not_established_in_inspected_material=None,
                    status_or_attribution_caveats=None,
                    recommended_drilldown_assets=[],
                ),
                RoleRequirementAssessment(
                    requirement_id="req-2",
                    overall_match_type="direct",
                    matched_alternatives=["retail"],
                    clause_assessments=[
                        RequirementClauseCoverage(
                            clause="Retail experience",
                            required_for_direct=False,
                            status="established",
                            notes=None,
                        ),
                        RequirementClauseCoverage(
                            clause="GS1 standards",
                            required_for_direct=False,
                            status="not_established",
                            notes="Optional alternative under match_logic=any.",
                        ),
                    ],
                    supporting_evidence=[
                        EvidenceAssessmentLink(
                            passage_id=ctx_p.passage_id,
                            source_ref=ctx_p.source_ref,
                            quoted_excerpt="Led retail automation architecture for European supermarket accounts",
                            evidence_role="candidate_action",
                            attribution_status="candidate_personal",
                            passage_support_type="direct",
                            matched_alternatives=["retail"],
                            candidate_contribution="Led retail automation architecture.",
                            supported_scope="European retail accounts.",
                            attribution_or_status_notes=None,
                        ),
                        EvidenceAssessmentLink(
                            passage_id=shared_p.passage_id,
                            source_ref=shared_p.source_ref,
                            quoted_excerpt="Collaborated on store dashboard rollout",
                            evidence_role="candidate_action",
                            attribution_status="shared_or_team",
                            passage_support_type="partial",
                            matched_alternatives=[],
                            candidate_contribution=None,
                            supported_scope="Store dashboard rollout (in progress).",
                            attribution_or_status_notes="Individual share within team unspecified; rollout in_progress.",
                        ),
                    ],
                    context_evidence=[],
                    assessment_summary="Retail alternative directly supported; GS1 unestablished in this bundle.",
                    not_established_in_inspected_material="GS1 standards not established in role bundle 'acme-lead'.",
                    status_or_attribution_caveats="Dashboard rollout is in_progress.",
                    recommended_drilldown_assets=["acme-system-ref"],
                ),
                RoleRequirementAssessment(
                    requirement_id="req-3",
                    overall_match_type="unsupported",
                    matched_alternatives=[],
                    clause_assessments=[
                        RequirementClauseCoverage(
                            clause="Production Rust kernel engineering",
                            required_for_direct=True,
                            status="not_established",
                            notes=None,
                        )
                    ],
                    supporting_evidence=[],
                    context_evidence=[
                        EvidenceAssessmentLink(
                            passage_id=sys_p.passage_id,
                            source_ref=sys_p.source_ref,
                            quoted_excerpt="Enterprise Apigee X gateway and Kafka event backbone",
                            evidence_role="contextual_evidence",
                            attribution_status="not_applicable",
                            passage_support_type="contextual",
                            matched_alternatives=[],
                            candidate_contribution=None,
                            supported_scope="Shows Apigee/Kafka stack only; no Rust kernel work.",
                            attribution_or_status_notes="Inspected at context_card_only depth.",
                        )
                    ],
                    assessment_summary="No Rust kernel evidence in inspected role bundle.",
                    not_established_in_inspected_material="Rust kernel work not established in role bundle 'acme-lead'.",
                    status_or_attribution_caveats=None,
                    recommended_drilldown_assets=[],
                ),
            ],
            bundle_context_notes=["Partner squad owned POS adapter code."],
        )
        assert validate_role_assessment_output(valid_output, bundle, reqs).role_slug == "acme-lead"

        # Guard 1: system_context_only passage cited as candidate_action must fail
        bad_sys = valid_output.model_copy(deep=True)
        bad_sys.requirement_assessments[0].supporting_evidence[0] = EvidenceAssessmentLink(
            passage_id=sys_p.passage_id,
            source_ref=sys_p.source_ref,
            quoted_excerpt="Enterprise Apigee X gateway",
            evidence_role="candidate_action",
            attribution_status="candidate_personal",
            passage_support_type="direct",
            matched_alternatives=[],
            candidate_contribution="Fabricated personal work.",
            supported_scope="Apigee",
            attribution_or_status_notes=None,
        )
        with pytest.raises(ValueError, match="system_context_only"):
            validate_role_assessment_output(bad_sys, bundle, reqs)

        # Guard 2: partner_or_external passage cited as shared_or_team must fail
        bad_partner = valid_output.model_copy(deep=True)
        bad_partner.requirement_assessments[0].supporting_evidence[0] = EvidenceAssessmentLink(
            passage_id=partner_p.passage_id,
            source_ref=partner_p.source_ref,
            quoted_excerpt="Partner squad delivered POS adapter",
            evidence_role="candidate_action",
            attribution_status="shared_or_team",
            passage_support_type="partial",
            matched_alternatives=[],
            candidate_contribution="Claimed partner work.",
            supported_scope="POS",
            attribution_or_status_notes=None,
        )
        with pytest.raises(ValueError, match="system_context_only/partner"):
            validate_role_assessment_output(bad_partner, bundle, reqs)

        # Guard 3: unknown-attribution passage upgraded to shared_or_team must fail
        bad_unk = valid_output.model_copy(deep=True)
        bad_unk.requirement_assessments[0].supporting_evidence[0] = EvidenceAssessmentLink(
            passage_id=unk_p.passage_id,
            source_ref=unk_p.source_ref,
            quoted_excerpt="Archived architecture overview",
            evidence_role="candidate_action",
            attribution_status="shared_or_team",
            passage_support_type="partial",
            matched_alternatives=[],
            candidate_contribution=None,
            supported_scope="Cloud",
            attribution_or_status_notes="Team effort.",
        )
        with pytest.raises(ValueError, match="unknown-attribution"):
            validate_role_assessment_output(bad_unk, bundle, reqs)

        # Guard 4: neighbor-passage quoted_excerpt drift rejected
        bad_excerpt = valid_output.model_copy(deep=True)
        bad_excerpt.requirement_assessments[0].supporting_evidence[0].quoted_excerpt = (
            "Built real-time telemetry ingestion in Python"
        )
        with pytest.raises(ValueError, match="quoted_excerpt not found in cited passage"):
            validate_role_assessment_output(bad_excerpt, bundle, reqs)

        # Guard 5: other_role and cross_tenure_shared passages rejected as candidate_action
        bad_other_role = valid_output.model_copy(deep=True)
        bad_other_role.requirement_assessments[0].supporting_evidence[0] = EvidenceAssessmentLink(
            passage_id=other_role_p.passage_id,
            source_ref=other_role_p.source_ref,
            quoted_excerpt="Expanded cloud backend across multi-cloud clusters at Beta",
            evidence_role="candidate_action",
            attribution_status="candidate_personal",
            passage_support_type="direct",
            matched_alternatives=[],
            candidate_contribution="Beta work misattributed to Acme.",
            supported_scope="Cloud",
            attribution_or_status_notes=None,
        )
        with pytest.raises(ValueError, match="role_membership='other_role'"):
            validate_role_assessment_output(bad_other_role, bundle, reqs)

        bad_shared_tenure = valid_output.model_copy(deep=True)
        bad_shared_tenure.requirement_assessments[0].supporting_evidence[0] = EvidenceAssessmentLink(
            passage_id=shared_tenure_p.passage_id,
            source_ref=shared_tenure_p.source_ref,
            quoted_excerpt="Multi-tenure platform transitioning",
            evidence_role="candidate_action",
            attribution_status="shared_or_team",
            passage_support_type="partial",
            matched_alternatives=[],
            candidate_contribution=None,
            supported_scope="Transition",
            attribution_or_status_notes="Shared note.",
        )
        with pytest.raises(ValueError, match="role_membership='cross_tenure_shared'"):
            validate_role_assessment_output(bad_shared_tenure, bundle, reqs)

        # Guard 6: contextual_evidence inside supporting_evidence rejected by schema partition
        with pytest.raises(ValueError, match="supporting_evidence links must have evidence_role='candidate_action'"):
            RoleRequirementAssessment(
                requirement_id="req-1",
                overall_match_type="partial",
                matched_alternatives=[],
                clause_assessments=[
                    RequirementClauseCoverage(clause="K8s", required_for_direct=True, status="partial", notes=None)
                ],
                supporting_evidence=[
                    EvidenceAssessmentLink(
                        passage_id=sys_p.passage_id,
                        source_ref=sys_p.source_ref,
                        quoted_excerpt="Enterprise Apigee X gateway",
                        evidence_role="contextual_evidence",
                        attribution_status="not_applicable",
                        passage_support_type="contextual",
                        matched_alternatives=[],
                        candidate_contribution=None,
                        supported_scope="Context placed in wrong list.",
                        attribution_or_status_notes=None,
                    )
                ],
                context_evidence=[],
                assessment_summary="Invalid partition.",
                not_established_in_inspected_material=None,
                status_or_attribution_caveats=None,
                recommended_drilldown_assets=[],
            )

        # Guard 7: direct rating blocked when a required_for_direct clause is not_established
        with pytest.raises(ValueError, match="overall_match_type='direct' cannot have required clause"):
            RoleRequirementAssessment(
                requirement_id="req-1",
                overall_match_type="direct",
                matched_alternatives=[],
                clause_assessments=[
                    RequirementClauseCoverage(
                        clause="Set standards", required_for_direct=True, status="established", notes=None
                    ),
                    RequirementClauseCoverage(
                        clause="Mentor engineers", required_for_direct=True, status="not_established", notes=None
                    ),
                ],
                supporting_evidence=[valid_output.requirement_assessments[0].supporting_evidence[0]],
                context_evidence=[],
                assessment_summary="Mentoring missing.",
                not_established_in_inspected_material="Mentoring not established.",
                status_or_attribution_caveats=None,
                recommended_drilldown_assets=[],
            )

        # Guard 8: invented alternative rejected
        bad_alt = valid_output.model_copy(deep=True)
        bad_alt.requirement_assessments[1].supporting_evidence[0].matched_alternatives = ["invented-alt"]
        bad_alt.requirement_assessments[1].matched_alternatives = ["invented-alt"]
        with pytest.raises(ValueError, match="invented alternative"):
            validate_role_assessment_output(bad_alt, bundle, reqs)

        # Guard 9: drilldown asset not at context_card_only rejected
        bad_drill = valid_output.model_copy(deep=True)
        bad_drill.requirement_assessments[1].recommended_drilldown_assets = ["acme-mixed-study"]
        with pytest.raises(ValueError, match="not a context_card_only asset"):
            validate_role_assessment_output(bad_drill, bundle, reqs)

        # Guard 10: missing requirement rejected
        bad_cov = valid_output.model_copy(deep=True)
        bad_cov.requirement_assessments = bad_cov.requirement_assessments[:2]
        with pytest.raises(ValueError, match="omitted verified requirement"):
            validate_role_assessment_output(bad_cov, bundle, reqs)

        # Guard 11: Markdown emphasis/backticks stripped from excerpt still match verbatim passage
        md_passage = bundle.achievement_passages[0].model_copy(
            update={"verbatim_text": "Authored **`PR #1`** (plugin packaging), **`PR #2`**"}
        )
        md_bundle = bundle.model_copy(update={"achievement_passages": [md_passage, *bundle.achievement_passages[1:]]})
        md_output = valid_output.model_copy(deep=True)
        md_output.requirement_assessments[0].supporting_evidence[0].quoted_excerpt = (
            "authored `PR #1` (plugin packaging), `PR #2`"
        )
        validate_role_assessment_output(md_output, md_bundle, reqs)

        # Guard 12: contextual_evidence allows attribution_status='candidate_personal' with candidate_contribution=None
        ctx_personal_link = EvidenceAssessmentLink(
            passage_id=bundle.context_passages[0].passage_id,
            source_ref=bundle.context_passages[0].source_ref,
            quoted_excerpt="Led retail automation architecture",
            evidence_role="contextual_evidence",
            attribution_status="candidate_personal",
            passage_support_type="contextual",
            matched_alternatives=[],
            candidate_contribution=None,
            supported_scope="Background retail context.",
            attribution_or_status_notes=None,
        )
        assert ctx_personal_link.candidate_contribution is None

        # Guard 13: Parenthetical elision and ordered comma-spliced verbatim segments match cited passage
        paren_passage = bundle.achievement_passages[0].model_copy(
            update={
                "verbatim_text": (
                    "Built VendingDemo (HTML/JS + fiscal/RCM integration), VendingDemo_RealSense "
                    "(Qt 5, Ingenico payment, **N&W Canto/Samba** protocol), and presented at "
                    "**IDF San Francisco** (`73%` approval rating) and **Digital Signage Trends**."
                )
            }
        )
        paren_bundle = bundle.model_copy(
            update={"achievement_passages": [paren_passage, *bundle.achievement_passages[1:]]}
        )
        paren_output = valid_output.model_copy(deep=True)
        paren_output.requirement_assessments[0].supporting_evidence[0].quoted_excerpt = (
            "presented at IDF San Francisco and Digital Signage Trends"
        )
        validate_role_assessment_output(paren_output, paren_bundle, reqs)
        paren_output.requirement_assessments[0].supporting_evidence[0].quoted_excerpt = (
            "fiscal/RCM integration, Ingenico payment, N&W Canto/Samba protocol"
        )
        validate_role_assessment_output(paren_output, paren_bundle, reqs)

        # Guard 14: >=85% token similarity tolerates minor inflection (owning -> owned) while rejecting drift
        inflect_passage = bundle.achievement_passages[0].model_copy(
            update={"verbatim_text": "Governing partner deliveries while owning CMake cross-platform builds."}
        )
        inflect_bundle = bundle.model_copy(
            update={"achievement_passages": [inflect_passage, *bundle.achievement_passages[1:]]}
        )
        inflect_output = valid_output.model_copy(deep=True)
        inflect_output.requirement_assessments[0].supporting_evidence[0].quoted_excerpt = (
            "owned CMake cross-platform builds"
        )
        validate_role_assessment_output(inflect_output, inflect_bundle, reqs)

    def test_cli_runner_persists_complete_snapshot_and_records_context_limit_feasibility_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wiki_dir = tmp_path / "vault"
        _seed_synthetic_wiki(wiki_dir)
        step1b = _write_pinned_step1b(tmp_path / "stage1-runs" / "example-jd" / "runs" / "r1" / "1b_requirements.json")
        out_root = tmp_path / "stage2-out"

        bundle = build_role_assessment_bundle(wiki_dir, "acme-lead")
        id_to_ref, _ = build_prompt_ref_maps(bundle)
        ach_p = bundle.achievement_passages[0]
        ctx_p = bundle.context_passages[0]
        ach_ref = id_to_ref[ach_p.passage_id]
        ctx_ref = id_to_ref[ctx_p.passage_id]
        fake_ok = LLMRoleAssessmentOutput(
            role_slug="acme-lead",
            requirement_assessments=[
                LLMRoleRequirementAssessment(
                    requirement_id="req-1",
                    overall_match_type="partial",
                    matched_alternatives=[],
                    clause_assessments=[
                        RequirementClauseCoverage(
                            clause="Kubernetes platform", required_for_direct=True, status="established", notes=None
                        ),
                        RequirementClauseCoverage(
                            clause="Python telemetry", required_for_direct=True, status="not_established", notes=None
                        ),
                    ],
                    supporting_evidence=[
                        LLMEvidenceAssessmentLink(
                            passage_id=ach_ref,
                            quoted_excerpt="Automated Kubernetes deployments across production clusters",
                            evidence_role="candidate_action",
                            attribution_status="candidate_personal",
                            passage_support_type="partial",
                            matched_alternatives=[],
                            candidate_contribution="Automated K8s.",
                            supported_scope="Kubernetes",
                            attribution_or_status_notes=f"See {ach_ref} for Kubernetes detail.",
                        )
                    ],
                    context_evidence=[],
                    assessment_summary=f"K8s supported in {ach_ref}.",
                    not_established_in_inspected_material="Python part not cited here.",
                    status_or_attribution_caveats=None,
                    recommended_drilldown_assets=[],
                ),
                LLMRoleRequirementAssessment(
                    requirement_id="req-2",
                    overall_match_type="direct",
                    matched_alternatives=["retail"],
                    clause_assessments=[
                        RequirementClauseCoverage(
                            clause="Retail experience", required_for_direct=False, status="established", notes=None
                        ),
                        RequirementClauseCoverage(
                            clause="GS1 standards", required_for_direct=False, status="not_established", notes=None
                        ),
                    ],
                    supporting_evidence=[
                        LLMEvidenceAssessmentLink(
                            passage_id=ctx_ref,
                            quoted_excerpt="Led retail automation architecture for European supermarket accounts",
                            evidence_role="candidate_action",
                            attribution_status="candidate_personal",
                            passage_support_type="direct",
                            matched_alternatives=["retail"],
                            candidate_contribution="Led retail automation.",
                            supported_scope="Retail accounts.",
                            attribution_or_status_notes=None,
                        )
                    ],
                    context_evidence=[],
                    assessment_summary="Retail supported.",
                    not_established_in_inspected_material="GS1 not established in role bundle.",
                    status_or_attribution_caveats=None,
                    recommended_drilldown_assets=["acme-system-ref"],
                ),
                LLMRoleRequirementAssessment(
                    requirement_id="req-3",
                    overall_match_type="unsupported",
                    matched_alternatives=[],
                    clause_assessments=[
                        RequirementClauseCoverage(
                            clause="Rust kernel", required_for_direct=True, status="not_established", notes=None
                        )
                    ],
                    supporting_evidence=[],
                    context_evidence=[],
                    assessment_summary="Unsupported in this role.",
                    not_established_in_inspected_material="Rust kernel not established in role bundle 'acme-lead'.",
                    status_or_attribution_caveats=None,
                    recommended_drilldown_assets=[],
                ),
            ],
            bundle_context_notes=["Context note."],
        )

        run_dir, out, _ = run_stage2_role_assessment(
            from_step1b=step1b,
            role_slug="acme-lead",
            wiki_dir=wiki_dir,
            output_root=out_root,
            tag="unit",
            llm=_FakeStructuredLLM(fake_ok),
        )
        assert out.role_slug == "acme-lead"
        # Compact prompt ref hydrated to canonical SHA-256 passage_id & scrubbed from prose
        assert out.requirement_assessments[0].supporting_evidence[0].passage_id == ach_p.passage_id
        assert ach_ref not in out.requirement_assessments[0].assessment_summary
        assert ach_p.source_ref in out.requirement_assessments[0].assessment_summary
        assert (run_dir / "inputs" / "1b_requirements.json").exists()
        assert (run_dir / "inputs" / "sources" / "wiki" / "experiences" / "acme-lead.md").exists()
        assert (run_dir / "2a_input_bundle.json").exists()
        assert (run_dir / "2a_role_assessment.json").exists()
        md_text = (run_dir / "2a_role_assessment.md").read_text(encoding="utf-8")
        assert "Verbatim Cited Passage" in md_text
        assert "Quoted Excerpt:" in md_text
        assert "Clause Coverage:" in md_text
        assert "acme-system-ref" in md_text
        assert "do **not** prove semantic entailment" in md_text

        # Context-limit error writes 2a_failed_feasibility.json + .md and re-raises without truncating
        with pytest.raises(RuntimeError, match="Structured LLM invocation failed"):
            run_stage2_role_assessment(
                from_step1b=step1b,
                role_slug="acme-lead",
                wiki_dir=wiki_dir,
                output_root=out_root,
                tag="ctx-fail",
                llm=_FakeStructuredLLM(RuntimeError("maximum context length exceeded (128000 tokens)")),
            )
        failed_dirs = list((out_root / "example-jd" / "acme-lead" / "runs").glob("*_ctx-fail_*"))
        assert len(failed_dirs) == 1
        fail_payload = json.loads((failed_dirs[0] / "2a_failed_feasibility.json").read_text(encoding="utf-8"))
        assert fail_payload["failure_kind"] == "context_limit"
        assert fail_payload["total_chars"] == bundle.total_chars
        assert (failed_dirs[0] / "2a_failed_feasibility.md").exists()

        # Missing STEPS.REQUIREMENT_MAPPING fails fast with KeyError
        monkeypatch.setattr(
            "generation.role_assessment.get_step_config_summary",
            lambda _step: (_ for _ in ()).throw(KeyError("REQUIREMENT_MAPPING")),
        )
        with pytest.raises(KeyError, match="REQUIREMENT_MAPPING"):
            assess_single_role(bundle, [JobRequirement(id="req-1", text="t")], {})

    def test_invoke_structured_llm_streams_chat_openai_chunks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        payload_json = LLMRoleAssessmentOutput(
            role_slug="acme-lead",
            requirement_assessments=[
                LLMRoleRequirementAssessment(
                    requirement_id="req-1",
                    overall_match_type="unsupported",
                    matched_alternatives=[],
                    clause_assessments=[
                        RequirementClauseCoverage(
                            clause="Rust kernel", required_for_direct=True, status="not_established", notes=None
                        )
                    ],
                    supporting_evidence=[],
                    context_evidence=[],
                    assessment_summary="Not established in this role.",
                    not_established_in_inspected_material="Rust kernel not established.",
                    status_or_attribution_caveats=None,
                    recommended_drilldown_assets=[],
                )
            ],
            bundle_context_notes=[],
        ).model_dump_json()
        midpoint = len(payload_json) // 2
        model = ChatOpenAI(model="gpt-4.1-mini", api_key="sk-test", max_retries=0)  # type: ignore[arg-type]
        seen_kwargs: dict[str, Any] = {}

        def _fake_stream(_self: Any, _messages: list[Any], **kwargs: Any) -> list[AIMessageChunk]:
            seen_kwargs.update(kwargs)
            return [
                AIMessageChunk(content=payload_json[:midpoint]),
                AIMessageChunk(content=payload_json[midpoint:]),
            ]

        monkeypatch.setattr(ChatOpenAI, "stream", _fake_stream)
        parsed = invoke_structured_llm(model, LLMRoleAssessmentOutput, [HumanMessage(content="test")])
        assert isinstance(parsed, LLMRoleAssessmentOutput)
        assert parsed.role_slug == "acme-lead"
        assert seen_kwargs.get("response_format") == {"type": "json_object"}

    def test_unsupported_allows_partial_clause_but_rejects_established_clause(self) -> None:
        ok = RoleRequirementAssessment(
            requirement_id="req-7",
            overall_match_type="unsupported",
            matched_alternatives=[],
            clause_assessments=[
                RequirementClauseCoverage(
                    clause="Lead AI development", required_for_direct=True, status="not_established", notes=None
                ),
                RequirementClauseCoverage(
                    clause="Quality gates", required_for_direct=True, status="partial", notes="Generic CMake only."
                ),
            ],
            supporting_evidence=[],
            context_evidence=[],
            assessment_summary="Core AI clause not established; only generic hardening exists.",
            not_established_in_inspected_material="AI development not established.",
            status_or_attribution_caveats=None,
            recommended_drilldown_assets=[],
        )
        assert ok.overall_match_type == "unsupported"
        with pytest.raises(ValueError, match="cannot contain clause"):
            RoleRequirementAssessment(
                requirement_id="req-7",
                overall_match_type="unsupported",
                matched_alternatives=[],
                clause_assessments=[
                    RequirementClauseCoverage(
                        clause="Quality gates", required_for_direct=True, status="established", notes=None
                    )
                ],
                supporting_evidence=[],
                context_evidence=[],
                assessment_summary="Invalid.",
                not_established_in_inspected_material="Missing.",
                status_or_attribution_caveats=None,
                recommended_drilldown_assets=[],
            )
