"""Offline unit tests for `kb-fix --scope assets` safe mechanical migrations and non-inventing rules."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from kb_fix_assets import format_asset_fix_report, run_kb_fix_assets
from schemas.wiki_input_models import compute_markdown_body_sha256


def _write_md(path: Path, frontmatter: dict[str, Any], body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fm_yaml = yaml.safe_dump(frontmatter, sort_keys=False).strip()
    path.write_text(f"---\n{fm_yaml}\n---\n\n{body.lstrip()}", encoding="utf-8")
    return path


def _load_fm(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    parts = raw.split("---", 2)
    assert len(parts) == 3
    parsed = yaml.safe_load(parts[1])
    assert isinstance(parsed, dict)
    return parsed


class TestKbFixAssets:
    """Tests for safe mechanical edits, authoritative link sync, and refusal to guess factual fields."""

    def test_dry_run_proposes_mechanical_edits_and_never_guesses_attribution_or_status(
        self, tmp_path: Path
    ) -> None:
        exp = _write_md(
            tmp_path / "wiki" / "experiences" / "acme-lead.md",
            {
                "type": "experience",
                "title": "Lead at Acme",
                "organization": "[[acme]]",
                "dates": None,
                "start": "2020-01-01",
                "end": "2023-01-01",
                "employment_type": "Permanent",
                "sources": ["cv.pdf"],
            },
            "# Lead at Acme\n",
        )
        cs = _write_md(
            tmp_path / "wiki" / "case-studies" / "acme-platform.md",
            {
                "type": "case-study",
                "title": "Acme Platform",
                "organization": "[[acme]]",
                "related_experience": "[[acme-lead]]",
                "dates": {"start": "2021-01-01", "end": "2022-01-01"},
                "skills": ["python"],
                "sources": ["whitepaper.md"],
            },
            "# Acme Platform\n\n## Context & System Overview\nDetails.\n",
        )
        exp_before = exp.read_text(encoding="utf-8")
        cs_before = cs.read_text(encoding="utf-8")

        report = run_kb_fix_assets(tmp_path, dry_run=True)

        assert exp.read_text(encoding="utf-8") == exp_before
        assert cs.read_text(encoding="utf-8") == cs_before
        assert report.written_count == 0

        text = format_asset_fix_report(report, dry_run=True)
        assert "type: 'case-study' -> 'case_study'" in text
        assert "synced 'case_studies' from source-backed asset frontmatter: +acme-platform" in text
        assert "Confirm delivery_status" in text
        assert "Confirm candidate_attribution" in text

        # Apply non-dry-run: mechanical edits applied, factual fields NEVER guessed
        applied = run_kb_fix_assets(tmp_path, dry_run=False)
        assert applied.written_count == 2
        updated_exp = _load_fm(exp)
        assert updated_exp["dates"] == {"start": "2020-01-01", "end": "2023-01-01"}
        assert "start" not in updated_exp
        assert updated_exp["case_studies"] == ["[[acme-platform]]"]

        updated_cs = _load_fm(cs)
        assert updated_cs["type"] == "case_study"
        assert "delivery_status" not in updated_cs
        assert "candidate_attribution" not in updated_cs

    def test_refuses_to_auto_add_related_experience_on_orphan_forward_link_or_refresh_stale_hash(
        self, tmp_path: Path
    ) -> None:
        _write_md(
            tmp_path / "wiki" / "experiences" / "role-x.md",
            {
                "type": "experience",
                "title": "Role X",
                "organization": "[[org-x]]",
                "dates": {"start": "2020-01-01", "end": "2022-01-01"},
                "case_studies": ["[[study-y]]"],
                "sources": ["cv.pdf"],
            },
            "# Role X\n",
        )
        _write_md(
            tmp_path / "wiki" / "experiences" / "role-y.md",
            {
                "type": "experience",
                "title": "Role Y",
                "organization": "[[org-y]]",
                "dates": {"start": "2022-01-01", "end": "2024-01-01"},
                "case_studies": ["[[study-y]]"],
                "sources": ["cv.pdf"],
            },
            "# Role Y\n",
        )
        body = "## Context & System Overview\nModified body content.\n"
        study = _write_md(
            tmp_path / "wiki" / "case-studies" / "study-y.md",
            {
                "type": "case_study",
                "title": "Study Y",
                "organization": "[[org-y]]",
                "related_experience": "[[role-y]]",
                "dates": {"start": "2022-06-01", "end": "2023-06-01"},
                "delivery_status": "delivered",
                "candidate_attribution": "system_context_only",
                "context_card": {
                    "summary": "Summary.",
                    "domains": ["cloud"],
                    "key_systems": [],
                    "scale_metrics": [],
                    "limitations": [],
                    "body_sha256": "a" * 64,
                },
                "skills": ["cloud"],
                "sources": ["doc.md"],
            },
            body,
        )

        report = run_kb_fix_assets(tmp_path, dry_run=False)
        assert report.written_count == 0
        # study-y was NOT mutated: related_experience stayed role-y and stale hash was NOT silently updated
        fm_after = _load_fm(study)
        assert fm_after["related_experience"] == "[[role-y]]"
        assert fm_after["context_card"]["body_sha256"] == "a" * 64

        rendered = format_asset_fix_report(report)
        assert "ORPHAN_FORWARD_LINK" in rendered
        assert compute_markdown_body_sha256(body) in rendered

    def test_reports_unwritable_path_cleanly(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _write_md(
            tmp_path / "wiki" / "case-studies" / "readonly-study.md",
            {
                "type": "case-study",
                "title": "Readonly",
                "organization": "[[acme]]",
                "related_experience": "[[acme-lead]]",
                "dates": {"start": "2021-01-01", "end": "2022-01-01"},
                "skills": ["python"],
                "sources": ["doc.md"],
            },
            "## Context & System Overview\nText.\n",
        )
        monkeypatch.setattr("kb_fix_assets.os.access", lambda _p, _m: False)

        report = run_kb_fix_assets(tmp_path, dry_run=False)
        assert report.written_count == 0
        assert len(report.unwritable_paths) == 1
        assert "not writable" in format_asset_fix_report(report).lower()
