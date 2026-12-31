"""Offline contract tests for Milestone 3 Stage 1 graph cutover, handoff gates, and lossless retrieval."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from generate_cv_output import save_failed_stage1_snapshot, save_outputs
from generation.asset_retrieval import retrieve_typed_case_studies
from generation.evidence_mapping import extract_candidate_evidence_items
from generation.node_helpers import _load_and_resolve_experience_files, retrieve_typed_experiences
from generation.nodes import node_retriever
from generation.selection_nodes import node_evidence_selector, node_requirement_mapper


class TestTrueLosslessRetrieval:
    """Verify active retrieval retains same-organization/same-year roles and all linked case studies."""

    def test_same_org_same_year_promotion_and_linked_case_studies_reach_evidence_items(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        exp_dir = tmp_path / "wiki" / "experiences"
        cs_dir = tmp_path / "wiki" / "case-studies"
        exp_dir.mkdir(parents=True)
        cs_dir.mkdir(parents=True)

        (exp_dir / "acme-senior-engineer.md").write_text(
            "---\n"
            "type: experience\n"
            "title: Senior Software Engineer\n"
            "organization: '[[acme-corp]]'\n"
            "location: Amsterdam, Netherlands\n"
            "start: 2024-01-01\n"
            "end: 2024-06-30\n"
            "employment_type: full_time\n"
            "case_studies:\n"
            "  - '[[acme-ci-migration]]'\n"
            "sources:\n"
            "  - cv-2025.pdf\n"
            "---\n"
            "# Senior Software Engineer at Acme Corp\n"
            "- Built distributed build caching reducing CI latency by 45%.\n",
            encoding="utf-8",
        )
        (exp_dir / "acme-staff-engineer.md").write_text(
            "---\n"
            "type: experience\n"
            "title: Staff Software Engineer\n"
            "organization: '[[acme-corp]]'\n"
            "location: Amsterdam, Netherlands\n"
            "start: 2024-07-01\n"
            "end: Present\n"
            "employment_type: full_time\n"
            "case_studies:\n"
            "  - '[[acme-ai-gateway]]'\n"
            "sources:\n"
            "  - cv-2025.pdf\n"
            "---\n"
            "# Staff Software Engineer at Acme Corp\n"
            "- Architected enterprise AI gateway serving 12 product teams.\n",
            encoding="utf-8",
        )
        # Stub file < 50 chars must log warning and be skipped without crashing
        (exp_dir / "empty-stub.md").write_text("---\ntitle: Stub\n---\n", encoding="utf-8")

        (cs_dir / "acme-ci-migration.md").write_text(
            "---\n"
            "type: case-study\n"
            "title: Acme CI Migration\n"
            "related_experience: '[[acme-senior-engineer]]'\n"
            "sources:\n"
            "  - ci-notes.md\n"
            "---\n"
            "## Action\nMigrated 80 repositories to automated pipelines-as-a-service.\n"
            "## Result\nCut merge-to-production time from 4 hours to 22 minutes.\n",
            encoding="utf-8",
        )
        (cs_dir / "acme-ai-gateway.md").write_text(
            "---\n"
            "type: case-study\n"
            "title: Acme AI Gateway\n"
            "related_experience: '[[acme-staff-engineer]]'\n"
            "sources:\n"
            "  - ai-notes.md\n"
            "---\n"
            "## Action\nDesigned centralized model routing, evaluation, and EU AI Act observability.\n"
            "## Result\nReduced LLM spend by 38% across 12 teams.\n",
            encoding="utf-8",
        )

        with caplog.at_level(logging.WARNING):
            raw_loaded = _load_and_resolve_experience_files(wiki_dir=tmp_path)
        assert {item[1] for item in raw_loaded} == {"acme-senior-engineer.md", "acme-staff-engineer.md"}
        assert any("empty-stub.md" in rec.message for rec in caplog.records)

        typed_roles, slugs = retrieve_typed_experiences(wiki_dir=tmp_path)
        assert {r.slug for r in typed_roles} == {"acme-senior-engineer", "acme-staff-engineer"}
        linked_cs = {s.lower() for r in typed_roles for s in r.linked_case_studies}
        assert linked_cs == {"acme-ci-migration", "acme-ai-gateway"}

        typed_studies = retrieve_typed_case_studies(tmp_path, [], slugs, linked_cs)
        assert {cs.slug for cs in typed_studies} == {"acme-ci-migration", "acme-ai-gateway"}

        evidence_items = extract_candidate_evidence_items(
            experiences_raw=[{**r.model_dump(), "source_files": r.sources} for r in typed_roles],
            case_studies_raw=[cs.model_dump() for cs in typed_studies],
        )
        parent_roles = {item.parent_role_slug for item in evidence_items if item.source_type == "case_study"}
        assert parent_roles == {"acme-senior-engineer", "acme-staff-engineer"}


class TestStage1HandoffGatesAndExclusions:
    """Verify Gate 1 (strategy resolution), Gate 2 (verified requirements), and exclusion isolation."""

    def test_gate1_blocks_retriever_before_llm_on_needs_selection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_model = MagicMock()
        monkeypatch.setattr("generation.nodes.get_model_for_step", mock_model)

        state: dict[str, Any] = {
            "strategy_decision": {
                "location_status": "needs_selection",
                "target_region": None,
                "region_rule_id": "L2_locations_tie",
                "region_reason": "Multiple matches: germany, netherlands",
                "region_candidates": [
                    {
                        "slug": "germany",
                        "match_kind": "matched_candidate",
                        "rule_id": "L2_locations_tie",
                        "fit_reason": "matched Berlin",
                    },
                    {
                        "slug": "netherlands",
                        "match_kind": "matched_candidate",
                        "rule_id": "L2_locations_tie",
                        "fit_reason": "matched Netherlands",
                    },
                ],
                "region_override_applied": False,
                "unmatched_locations": ["Madrid"],
                "track_status": "resolved",
                "target_track": "engineering-management",
                "track_rule_id": "T2_stream_and_level",
                "track_reason": "Matched people_management",
                "track_candidates": [
                    {
                        "slug": "engineering-management",
                        "match_kind": "matched_candidate",
                        "rule_id": "T2_stream_and_level",
                        "fit_reason": "matched",
                    }
                ],
                "track_override_applied": False,
                "positioning_brief": {
                    "primary_track": "engineering-management",
                    "secondary_track": None,
                    "role_balance": "management_focused",
                    "primary_emphasis": "People Leadership",
                    "secondary_emphasis": None,
                    "scale_context": "scaleup_growth",
                    "remit_notes": [],
                    "job_core_priorities": [],
                    "job_preferred_differentiators": [],
                    "eligibility_gates": [],
                },
                "concurrent_role_policy": "primary_focus",
                "concurrent_role_rule_id": "V3_track_frontmatter_primary_focus",
                "concurrent_role_reason": "Declared primary_focus",
                "timeline_policy_status": "dates_preserved_selection_deferred",
                "adr0012_timeline_compliance_note": "Dates preserved.",
                "directives": None,
                "warnings": [],
            }
        }

        with pytest.raises(ValueError, match="Stage 1 strategy handoff gate blocked retrieval") as exc:
            node_retriever(state)  # type: ignore[arg-type]
        assert "--strategy <slug>" in str(exc.value)
        assert "germany, netherlands" in str(exc.value)
        mock_model.assert_not_called()

    def test_gate2_blocks_requirement_mapper_on_missing_or_zero_verified_requirements(self) -> None:
        with pytest.raises(ValueError, match="requires upstream requirements"):
            node_requirement_mapper({"job_description": "JD without Stage 1B"})  # type: ignore[arg-type]

        state_zero_verified: dict[str, Any] = {
            "job_description": "Some JD",
            "requirements": [
                {
                    "id": "req-1",
                    "text": "Unverified fabricated requirement",
                    "category": "core_technical",
                    "priority": "essential",
                    "weight": 1.8,
                    "keywords": ["Rust"],
                    "eligible_for_selection": False,
                }
            ],
            "excluded_unverified_requirements": [
                {"id": "req-1", "text": "Unverified fabricated requirement", "source_quote_status": "unmatched_quote"}
            ],
        }
        with pytest.raises(ValueError, match="0 quote-verified requirements remain"):
            node_requirement_mapper(state_zero_verified)  # type: ignore[arg-type]

    def test_excluded_requirement_cannot_affect_selector_coverage_and_is_recorded_in_manifest(self) -> None:
        verified_req = {
            "id": "req-1",
            "text": "Python backend engineering",
            "category": "core_technical",
            "priority": "essential",
            "weight": 1.5,
            "keywords": ["Python"],
            "eligible_for_selection": True,
        }
        excluded_req = {
            "id": "req-2",
            "text": "Unverified quantum computing requirement",
            "category": "core_technical",
            "priority": "essential",
            "weight": 2.0,
            "keywords": ["Quantum"],
            "eligible_for_selection": False,
        }
        candidate = {
            "id": "ev_1",
            "source_type": "experience",
            "source_ref": "wiki/experiences/acme.md#bullet-1",
            "source_files": ["cv.pdf"],
            "role_or_project": "Staff Engineer at Acme",
            "text": "Built scalable Python backend services handling 10k RPS.",
            "estimated_words": 9,
            "supports": [
                {
                    "requirement_id": "req-1",
                    "strength": "direct",
                    "relevance_score": 0.95,
                    "rationale": "Direct Python backend experience.",
                }
            ],
            "impact_assessment": 0.85,
            "existing_role_score": 0.9,
        }

        out_clean = node_evidence_selector(
            {  # type: ignore[arg-type]
                "requirements": [verified_req],
                "candidate_evidence": [candidate],
                "excluded_unverified_requirements": [],
            }
        )
        out_with_excluded = node_evidence_selector(
            {  # type: ignore[arg-type]
                "requirements": [verified_req, excluded_req],
                "candidate_evidence": [candidate],
                "excluded_unverified_requirements": [
                    {"id": "req-2", "text": excluded_req["text"], "source_quote_status": "unmatched_quote"}
                ],
            }
        )

        # Coverage & selected evidence must be 100% identical (excluded req has zero effect)
        assert out_with_excluded["selection_manifest"]["coverage_summary"] == (
            out_clean["selection_manifest"]["coverage_summary"]
        )
        assert len(out_with_excluded["selection_manifest"]["excluded_unverified_requirements"]) == 1
        assert out_with_excluded["selection_manifest"]["excluded_unverified_requirements"][0]["id"] == "req-2"


class TestFailedSnapshotAndDossierPersistence:
    """Verify failed-run Stage 1 snapshot preservation and stage1_analysis.json dossier output."""

    def test_failed_stage1_snapshot_saved_outside_wiki_applications(self, tmp_path: Path) -> None:
        wiki_dir = tmp_path / "llm-wiki"
        bad_root = wiki_dir / "applications" / "bad"
        partial = {
            "job_analysis": {"stated": {"target_role": "Senior EM"}},
            "requirements": [{"id": "req-1", "eligible_for_selection": True}],
            "strategy_decision": {"location_status": "needs_selection"},
        }

        with pytest.raises(ValueError, match="must not be written inside"):
            save_failed_stage1_snapshot(
                "jd/goodhabitz.txt", partial, wiki_dir, ValueError("tie"), root_dir=bad_root
            )

        safe_root = tmp_path / "stage1-runs"
        snap = save_failed_stage1_snapshot(
            "jd/goodhabitz.txt", partial, wiki_dir, ValueError("tie"), root_dir=safe_root
        )
        assert snap is not None and snap.is_file()
        loaded = json.loads(snap.read_text(encoding="utf-8"))
        assert loaded["failure_reason"] == "tie"
        assert loaded["strategy_decision"]["location_status"] == "needs_selection"

    def test_save_outputs_writes_stage1_analysis_json_in_dossier(self, tmp_path: Path) -> None:
        dossier_dir = tmp_path / "wiki" / "applications" / "acme" / "2026-12-31-lead"
        out_cv = tmp_path / "out" / "cv.md"
        args = argparse.Namespace(jd="jd/acme.md", out=str(out_cv))
        final_state: dict[str, Any] = {
            "evidence_validation": {"status": "role_bullet_provenance_passed"},
            "job_analysis": {"stated": {"target_role": "Lead"}},
            "requirements": [{"id": "req-1"}],
            "strategy_decision": {"target_region": "netherlands", "target_track": "staff-principal"},
            "stage1_run_metadata": {"job_analyzer": {"model_name": "test"}},
            "selection_manifest": {"selected_evidence": [], "excluded_unverified_requirements": []},
        }

        save_outputs(args, "# Draft CV", final_state, dossier_dir / "cv.md", "---\n---\n# Draft CV")
        s1_file = dossier_dir / "stage1_analysis.json"
        assert s1_file.is_file()
        parsed = json.loads(s1_file.read_text(encoding="utf-8"))
        assert parsed["strategy_decision"]["target_region"] == "netherlands"
        assert parsed["stage1_run_metadata"]["job_analyzer"]["model_name"] == "test"
