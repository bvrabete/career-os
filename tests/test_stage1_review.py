"""Offline unit tests for versioned, non-overwriting tools.stage1_review runs and prompt snapshots."""

import json
from pathlib import Path
from typing import Any

import pytest

from tools.stage1_review import (
    LATEST_JSON,
    STEP_1A_JSON,
    STEP_1B_JSON,
    STEP_1C_JSON,
    STEP_1C_MD,
    diff_stage1_runs,
    load_jd_text,
    load_step_state,
    render_stage1a_markdown,
    render_stage1b_markdown,
    render_stage1c_markdown,
    resolve_latest_step1a,
    run_stage1_cli,
    run_step_1a_and_save,
    run_step_1b_from_saved_1a,
    run_step_1c_from_saved_1a,
)


def _sample_1a_output(jd: str, prompt_sha: str = "a" * 64) -> dict[str, Any]:
    return {
        "job_description": jd,
        "target_role": "Lead Platform Engineer",
        "target_organization_slug": "example-co",
        "archive_organization_slug": "example-co",
        "job_analysis": {
            "stated": {
                "posting_organization_type": "direct_employer",
                "recruitment_agency_name": None,
                "target_employer_name": "Example Co",
                "target_organization_slug": "example-co",
                "unnamed_employer_descriptor": None,
                "target_role": "Lead Platform Engineer",
                "locations": ["Amsterdam"],
                "host_country": "Netherlands",
                "work_mode": "hybrid",
                "employment_contract": "permanent",
                "working_schedule": None,
                "stated_responsibilities": ["Lead platform architecture"],
            },
            "inferred": {
                "persona": "Technical platform leader.",
                "career_stream": "professional_ic",
                "career_level": "lead_principal",
                "leadership": {
                    "has_direct_reports": "explicit_no",
                    "role_balance": "hands_on_tech_lead",
                    "people_management_signals": [],
                    "technical_leadership_signals": ["Lead platform architecture"],
                    "assessment_summary": "Technical leadership without direct reports.",
                },
                "job_family": "Software Engineering",
                "industry_domain": None,
                "employer_archetype": "scaleup_growth",
                "keywords": ["Python", "Kubernetes"],
                "expectations": None,
                "interpretation_notes": ["Industry vertical is not stated."],
            },
        },
        "stage1_run_metadata": {
            "job_analyzer": {
                "step": "ANALYSIS",
                "provider": "openai",
                "model_name": "test-1a",
                "reasoning_effort": "low",
                "prompt_file": "analyzer.txt",
                "prompt_sha256": prompt_sha,
                "timestamp_utc": "2026-12-30T11:55:00+00:00",
            }
        },
    }


def _sample_1b_output(state: dict[str, Any], prompt_sha: str = "b" * 64, extra_text: str = "") -> dict[str, Any]:
    meta = dict(state.get("stage1_run_metadata") or {})
    meta["requirement_extractor"] = {
        "step": "REQUIREMENT_EXTRACTION",
        "provider": "openai",
        "model_name": "test-1b",
        "reasoning_effort": "low",
        "prompt_file": "requirement_mapper.txt",
        "prompt_sha256": prompt_sha,
        "timestamp_utc": "2026-12-30T11:56:00+00:00",
    }
    return {
        "requirements": [
            {
                "id": "req-1",
                "text": f"Python backend engineering{extra_text}",
                "category": "core_technical",
                "stated_requirement_level": "explicit_required",
                "source_section": "Requirements",
                "employer_label_text": "Must have",
                "priority": "essential",
                "weight": 1.8,
                "match_logic": "all",
                "alternatives": [],
                "caveat": None,
                "required_ownership": "hands-on delivery",
                "importance_rationale": "Explicitly marked Must have.",
                "keywords": ["Python"],
                "source_text": "Must have: Python backend engineering.",
                "additional_source_texts": ["Python"],
                "source_quote_verified": True,
                "source_quote_status": "exact_match",
                "source_section_verified": True,
                "employer_label_verified": True,
                "eligible_for_selection": True,
            },
            {
                "id": "req-2",
                "text": "Unmatched fabricated skill",
                "category": "domain_specialization",
                "stated_requirement_level": "explicit_preferred",
                "source_section": "Bonus",
                "employer_label_text": "Nice to have",
                "priority": "supporting",
                "weight": 0.7,
                "match_logic": "mixed",
                "alternatives": ["Retail", "Supply Chain"],
                "caveat": "Optional bonus domain.",
                "required_ownership": None,
                "importance_rationale": "Listed as bonus.",
                "keywords": ["Retail"],
                "source_text": "Not in JD.",
                "additional_source_texts": [],
                "source_quote_verified": False,
                "source_quote_status": "unmatched_quote",
                "source_section_verified": False,
                "employer_label_verified": False,
                "eligible_for_selection": False,
            },
        ],
        "eligibility_constraints": [
            {
                "id": "elig-1",
                "constraint_type": "language",
                "text": "Fluent English required",
                "stated_requirement_level": "explicit_required",
                "source_section": "Additional Details",
                "employer_label_text": "Required",
                "source_text": "Language Required: Fluent English.",
                "source_quote_verified": True,
                "source_quote_status": "exact_match",
                "source_section_verified": True,
                "employer_label_verified": True,
            }
        ],
        "excluded_unverified_requirements": [
            {"id": "req-2", "text": "Unmatched fabricated skill", "source_quote_status": "unmatched_quote"}
        ],
        "traceability_warnings": ["Requirement 'req-2' source_text was not found in the input JD."],
        "stage1_run_metadata": meta,
    }


class TestStage1ReviewTool:
    """Offline tests verifying immutable run folders, prompt snapshots, latest.json chaining, and diffs."""

    def test_load_jd_text_extracts_raw_section_from_dossier_markdown(self, tmp_path: Path) -> None:
        raw_txt = tmp_path / "plain.txt"
        raw_txt.write_text("Plain JD text.\n", encoding="utf-8")
        assert load_jd_text(raw_txt) == "Plain JD text."

        dossier_md = tmp_path / "jd.md"
        dossier_md.write_text(
            "---\ntype: job-description\n---\n\n## Role Overview\nSummary\n\n"
            "## Raw Job Description\n\nOriginal verbatim JD body.\n",
            encoding="utf-8",
        )
        assert load_jd_text(dossier_md) == "Original verbatim JD body."

    def test_immutable_run_folders_never_overwrite_and_snapshot_prompts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        jd_file = tmp_path / "sample-role.txt"
        jd_file.write_text("Requirements\nMust have: Python backend engineering.\n", encoding="utf-8")
        out_dir = tmp_path / "runs-root"

        calls: list[str] = []
        monkeypatch.setattr(
            "tools.stage1_review.node_job_analyzer",
            lambda s: (calls.append("1a") or _sample_1a_output(str(s["job_description"]))),
        )
        monkeypatch.setattr(
            "tools.stage1_review.node_requirement_extractor",
            lambda s: (calls.append("1b") or _sample_1b_output(s)),
        )

        # Two consecutive Step 1A runs must produce two distinct folders without overwriting
        _, json_1a_v1, md_1a_v1 = run_step_1a_and_save(jd_file, out_dir=out_dir, tag="v1-base")
        _, json_1a_v2, _ = run_step_1a_and_save(jd_file, out_dir=out_dir, tag="v2-repeat")
        assert json_1a_v1.parent != json_1a_v2.parent
        assert "v1-base" in json_1a_v1.parent.name
        assert "v2-repeat" in json_1a_v2.parent.name
        assert json_1a_v1.is_file() and md_1a_v1.is_file()
        assert (json_1a_v1.parent / "prompts" / "analyzer.txt").is_file()

        # latest.json points to the most recent 1A run
        assert resolve_latest_step1a(out_dir, "sample-role") == json_1a_v2
        latest_data = json.loads((out_dir / "sample-role" / LATEST_JSON).read_text(encoding="utf-8"))
        assert latest_data["latest_1a"].startswith("runs/")

        # Running Step 1B twice against frozen json_1a_v1 writes TWO separate 1B folders without re-running 1A
        _, json_1b_r1, _ = run_step_1b_from_saved_1a(json_1a_v1, tag="prompt-a")
        _, json_1b_r2, _ = run_step_1b_from_saved_1a(json_1a_v1, tag="prompt-b")
        assert calls == ["1a", "1a", "1b", "1b"]
        assert json_1b_r1.parent != json_1b_r2.parent
        assert json_1b_r1.parent != json_1a_v1.parent
        assert (json_1b_r1.parent / "prompts" / "requirement_mapper.txt").is_file()

        reloaded_1b = load_step_state(json_1b_r1)
        assert reloaded_1b["parent_step1a_json"] == str(json_1a_v1)
        assert reloaded_1b["stage1_run_metadata"]["job_analyzer"]["model_name"] == "test-1a"
        assert reloaded_1b["stage1_run_metadata"]["requirement_extractor"]["model_name"] == "test-1b"

    def test_diff_stage1_runs_shows_prompt_and_output_changes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        jd_file = tmp_path / "role.txt"
        jd_file.write_text("Requirements\nMust have: Python backend engineering.\n", encoding="utf-8")
        out_dir = tmp_path / "runs-root"

        prompt_texts = iter(["Prompt v1 line", "Prompt v2 improved line"])
        monkeypatch.setattr("tools.stage1_review.load_prompt", lambda _name: next(prompt_texts))
        monkeypatch.setattr(
            "tools.stage1_review.node_job_analyzer",
            lambda s: _sample_1a_output(str(s["job_description"])),
        )
        outputs_1b = iter(["", " (refined)"])
        monkeypatch.setattr(
            "tools.stage1_review.node_requirement_extractor",
            lambda s: _sample_1b_output(s, extra_text=next(outputs_1b)),
        )

        # Save one 1A run (uses load_prompt once — let's provide a separate mock for 1A vs 1B)
        monkeypatch.setattr("tools.stage1_review.load_prompt", lambda name: "Analyzer prompt v1")
        _, json_1a, _ = run_step_1a_and_save(jd_file, out_dir=out_dir)

        req_prompts = iter(["Req prompt v1\n", "Req prompt v2 with caveat\n"])
        monkeypatch.setattr("tools.stage1_review.load_prompt", lambda name: next(req_prompts))
        _, json_1b_a, _ = run_step_1b_from_saved_1a(json_1a, tag="a")
        _, json_1b_b, _ = run_step_1b_from_saved_1a(json_1a, tag="b")

        diff_text = diff_stage1_runs(json_1b_a.parent, json_1b_b.parent)
        assert "Req prompt v1" in diff_text
        assert "Req prompt v2 with caveat" in diff_text
        assert "(refined)" in diff_text

    def test_markdown_renderers_include_presence_only_labels_and_uncertainty(self) -> None:
        state_1a = _sample_1a_output("Requirements\nMust have: Python backend engineering.")
        md_1a = render_stage1a_markdown("sample-role.txt", state_1a)
        assert "Lead Platform Engineer" in md_1a
        assert "Technical Leadership vs. People Management" in md_1a
        assert "Role Balance" in md_1a
        assert "hands_on_tech_lead" in md_1a
        assert "inferred.industry_domain=None" in md_1a
        assert "test-1a" in md_1a

        full_state = {**state_1a, **_sample_1b_output(state_1a)}
        md_1b = render_stage1b_markdown("sample-role.txt", full_state)
        assert "Heading (presence)" in md_1b
        assert "Label (presence)" in md_1b
        assert "Alternatives" in md_1b
        assert "Caveat" in md_1b
        assert "Additional Quotes (1)" in md_1b
        assert "## Eligibility & Logistics (1)" in md_1b
        assert "Fluent English required" in md_1b
        assert "Employer-Stated Levels" in md_1b
        assert "System-Inferred Priorities" in md_1b
        assert "EXCLUDED" in md_1b
        assert "test-1b" in md_1b

    def test_rejects_output_dir_inside_wiki_applications(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wiki_dir = tmp_path / "llm-wiki"
        bad_out = wiki_dir / "applications" / "preview"
        jd_file = tmp_path / "role.txt"
        jd_file.write_text("Some JD", encoding="utf-8")
        monkeypatch.setattr(
            "tools.stage1_review.node_job_analyzer", lambda s: _sample_1a_output(str(s["job_description"]))
        )

        with pytest.raises(ValueError, match="applications"):
            run_step_1a_and_save(jd_file, bad_out, wiki_dir=wiki_dir)

    def test_cli_runs_both_in_one_folder_and_resumes_step_1b_into_new_folder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        jd_file = tmp_path / "demo.txt"
        jd_file.write_text("Requirements\nMust have: Python backend engineering.\n", encoding="utf-8")
        out_dir = tmp_path / "out"
        calls: list[str] = []

        monkeypatch.setattr(
            "tools.stage1_review.node_job_analyzer",
            lambda s: (calls.append("1a") or _sample_1a_output(str(s["job_description"]))),
        )
        monkeypatch.setattr(
            "tools.stage1_review.node_requirement_extractor",
            lambda s: (calls.append("1b") or _sample_1b_output(s)),
        )

        dirs_both = run_stage1_cli(
            jd_paths=[jd_file], out_dir=out_dir, step="both", tag="baseline", wiki_dir=tmp_path / "wiki"
        )
        assert calls == ["1a", "1b"]
        both_dir = dirs_both[0]
        assert (both_dir / STEP_1A_JSON).is_file()
        assert (both_dir / STEP_1B_JSON).is_file()
        assert (both_dir / "prompts" / "analyzer.txt").is_file()
        assert (both_dir / "prompts" / "requirement_mapper.txt").is_file()

        # Step 1b via --jd resolves latest_1a automatically and writes a NEW folder (never overwrites both_dir)
        dirs_1b = run_stage1_cli(
            jd_paths=[jd_file], out_dir=out_dir, step="1b", tag="iter2", wiki_dir=tmp_path / "wiki"
        )
        assert calls == ["1a", "1b", "1b"]
        assert dirs_1b[0] != both_dir
        assert (dirs_1b[0] / STEP_1B_JSON).is_file()
        assert (both_dir / STEP_1B_JSON).is_file()

    def test_step_1c_runs_deterministically_from_saved_1a_and_supports_all_and_diff(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wiki = tmp_path / "wiki"
        loc_dir = wiki / "wiki" / "strategies" / "locations"
        trk_dir = wiki / "wiki" / "strategies" / "tracks"
        loc_dir.mkdir(parents=True)
        trk_dir.mkdir(parents=True)
        (loc_dir / "netherlands.md").write_text(
            "---\ntype: strategy-location\nregions: [Netherlands, Amsterdam]\n"
            "aliases: [nl, netherlands]\nis_fallback: false\nmax_pages: 3\n"
            "page_limit_mode: preferred\n"
            "section_order: [summary, skills, experience, education, languages]\n"
            "pdf_template: templates/nl_modern.css\n---\n# NL\n- Direct factual tone.\n",
            encoding="utf-8",
        )
        (trk_dir / "staff-principal.md").write_text(
            "---\ntype: strategy-track\ntitle: Staff & Principal\ncareer_stream: professional_ic\n"
            "career_levels: [lead_principal]\norg_culture: corporate\n"
            "concurrent_role_policy: primary_focus\n---\n# Staff\n- Emphasize architecture.\n",
            encoding="utf-8",
        )
        (trk_dir / "executive.md").write_text(
            "---\ntype: strategy-track\ntitle: Executive\ncareer_stream: executive\n"
            "career_levels: [director_vp, c_level]\norg_culture: corporate\n"
            "concurrent_role_policy: primary_focus\n---\n# Exec\n- Enterprise impact.\n",
            encoding="utf-8",
        )

        jd_file = tmp_path / "demo-1c.txt"
        jd_file.write_text("Requirements\nMust have: Python backend engineering.\n", encoding="utf-8")
        out_dir = tmp_path / "out"
        calls: list[str] = []
        monkeypatch.setattr(
            "tools.stage1_review.node_job_analyzer",
            lambda s: (calls.append("1a") or _sample_1a_output(str(s["job_description"]))),
        )
        monkeypatch.setattr(
            "tools.stage1_review.node_requirement_extractor",
            lambda s: (calls.append("1b") or _sample_1b_output(s)),
        )

        # --step all runs 1a + 1b + 1c into one shared immutable folder
        dirs_all = run_stage1_cli(
            jd_paths=[jd_file], out_dir=out_dir, step="all", tag="m2", wiki_dir=wiki
        )
        assert calls == ["1a", "1b"]
        all_dir = dirs_all[0]
        assert (all_dir / STEP_1A_JSON).is_file()
        assert (all_dir / STEP_1B_JSON).is_file()
        assert (all_dir / STEP_1C_JSON).is_file()
        assert (all_dir / STEP_1C_MD).is_file()

        # --step 1c with override runs 0 LLM calls and produces a distinct diffable folder (chaining from 1B)
        state_1c, json_1c, md_1c = run_step_1c_from_saved_1a(
            all_dir / STEP_1B_JSON, track_override="executive", tag="exec-ovr", wiki_dir=wiki
        )
        assert calls == ["1a", "1b"]
        assert state_1c["target_region"] == "netherlands"
        assert state_1c["target_track"] == "executive"
        assert state_1c["parent_step1b_json"] == str(all_dir / STEP_1B_JSON)
        md_text = render_stage1c_markdown("demo-1c.txt", state_1c)
        assert "Stage 1C — Deterministic Strategy Selection" in md_text
        assert "T0_cli_override" in md_text
        assert "declared_frontmatter" in md_text
        assert "Job Core Priorities (Top Verified Essential, 1)" in md_text
        assert "[req-1]" in md_text
        assert "req-2" not in md_text  # excluded unverified requirement never leaks into PositioningBrief
        assert "Eligibility / Logistics Gates (1)" in md_text
        assert "[elig-1]" in md_text
        assert md_1c.read_text(encoding="utf-8") == md_text

        diff_text = diff_stage1_runs(all_dir, json_1c.parent)
        assert "staff-principal" in diff_text
        assert "executive" in diff_text

        # --step 1c via --jd resolves latest_1a automatically
        dirs_1c_cli = run_stage1_cli(
            jd_paths=[jd_file], out_dir=out_dir, step="1c", tag="auto", wiki_dir=wiki
        )
        assert calls == ["1a", "1b"]
        assert (dirs_1c_cli[0] / STEP_1C_JSON).is_file()
