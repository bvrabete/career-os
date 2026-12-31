"""Unit tests for the kb-fix strategy migration and audit CLI."""

from pathlib import Path

import pytest
import yaml

from kb_fix import (
    StrategyFileMigration,
    audit_and_plan_strategy_fixes,
    format_kb_fix_report,
    run_kb_fix,
)


def _write_strategy(path: Path, frontmatter: dict[str, object], body: str = "Focus on clear outcomes.\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fm_yaml = yaml.safe_dump(frontmatter, sort_keys=False).strip()
    path.write_text(f"---\n{fm_yaml}\n---\n\n{body}", encoding="utf-8")
    return path


def _parse_frontmatter(path: Path) -> dict[str, object]:
    text = path.read_text(encoding="utf-8")
    parts = text.split("---", 2)
    assert len(parts) == 3
    parsed = yaml.safe_load(parts[1])
    assert isinstance(parsed, dict)
    return parsed


class TestKbFix:
    """Offline tests for kb-fix strategy inspection, dry-run diffs, interactive prompts, and writeability."""

    def test_dry_run_shows_structural_diff_and_reports_missing_policy_without_writing(self, tmp_path: Path) -> None:
        loc_file = _write_strategy(
            tmp_path / "wiki" / "strategies" / "locations" / "emea.md",
            {
                "type": "strategy",
                "title": "EMEA Strategy",
                "region": "Europe",
                "max_pages": 2,
            },
        )
        original = loc_file.read_text(encoding="utf-8")

        report = run_kb_fix(tmp_path, dry_run=True, non_interactive=True)

        assert loc_file.read_text(encoding="utf-8") == original
        assert len(report.migrations) == 1
        mig = report.migrations[0]
        assert isinstance(mig, StrategyFileMigration)
        assert mig.proposed_diff != ""
        assert "type: strategy-location" in mig.proposed_diff
        assert "regions:" in mig.proposed_diff
        # Missing policy keys are NEVER silently inferred
        assert "pdf_template" in mig.missing_policy_keys
        assert "is_fallback" in mig.missing_policy_keys
        assert "page_limit_mode" in mig.missing_policy_keys
        assert "section_order" in mig.missing_policy_keys
        # Missing aliases is flagged separately as a matching-affecting proposal, never applied silently
        assert mig.proposed_alias_stem == "emea"
        assert "aliases" in mig.matching_review_keys

    def test_non_interactive_applies_only_safe_structural_edits_not_aliases_or_policy(self, tmp_path: Path) -> None:
        loc_file = _write_strategy(
            tmp_path / "wiki" / "strategies" / "locations" / "netherlands.md",
            {
                "type": "strategy",
                "title": "Netherlands",
                "region": ["Netherlands", "Amsterdam"],
                "max_pages": 3,
                "page_limit_mode": "preferred",
                "section_order": ["summary", "skills", "experience", "education", "languages"],
                "pdf_template": "templates/nl_modern.css",
                "is_fallback": False,
            },
        )

        report = run_kb_fix(tmp_path, dry_run=False, non_interactive=True)

        assert report.written_count == 1
        updated = _parse_frontmatter(loc_file)
        assert updated["type"] == "strategy-location"
        assert updated["regions"] == ["Netherlands", "Amsterdam"]
        assert "region" not in updated
        # Matching-affecting aliases is NOT silently written in non-interactive mode
        assert "aliases" not in updated
        assert report.migrations[0].matching_review_keys == ["aliases"]

    def test_interactive_prompts_for_missing_policy_and_confirms_aliases(self, tmp_path: Path) -> None:
        loc_file = _write_strategy(
            tmp_path / "wiki" / "strategies" / "locations" / "remote.md",
            {
                "type": "strategy-location",
                "title": "Remote",
                "regions": ["Remote"],
                "max_pages": 2,
                "page_limit_mode": "preferred",
                "section_order": ["summary", "skills", "experience", "education", "languages"],
                "pdf_template": "templates/base.css",
            },
        )
        answers = iter(["true", "remote, global-remote"])
        report = run_kb_fix(
            tmp_path,
            dry_run=False,
            non_interactive=False,
            input_fn=lambda _prompt: next(answers),
        )

        assert report.written_count == 1
        updated = _parse_frontmatter(loc_file)
        assert updated["is_fallback"] is True
        assert updated["aliases"] == ["remote", "global-remote"]
        assert report.unresolved_count == 0

    def test_track_strategy_audit_detects_missing_policy_fields(self, tmp_path: Path) -> None:
        _write_strategy(
            tmp_path / "wiki" / "strategies" / "tracks" / "general.md",
            {
                "type": "strategy-track",
                "title": "General IC",
                "seniority_levels": ["Senior"],
            },
        )

        migrations = audit_and_plan_strategy_fixes(tmp_path)

        assert len(migrations) == 1
        assert set(migrations[0].missing_policy_keys) == {
            "org_culture",
            "concurrent_role_policy",
            "career_stream",
            "career_levels",
        }

    def test_unwritable_file_is_reported_cleanly_without_crashing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        loc_file = _write_strategy(
            tmp_path / "wiki" / "strategies" / "locations" / "france.md",
            {
                "type": "strategy",
                "title": "France",
                "region": ["France"],
                "aliases": ["france"],
                "max_pages": 2,
                "page_limit_mode": "preferred",
                "section_order": ["summary", "skills", "experience", "education"],
                "pdf_template": "templates/base.css",
                "is_fallback": False,
            },
        )

        def _deny_write(self: Path, *args: object, **kwargs: object) -> int:
            raise PermissionError(f"Read-only path: {self}")

        monkeypatch.setattr(Path, "write_text", _deny_write)

        report = run_kb_fix(tmp_path, dry_run=False, non_interactive=True)

        assert report.written_count == 0
        assert len(report.unwritable_paths) == 1
        assert report.unwritable_paths[0] == str(loc_file)
        assert report.migrations[0].proposed_diff != ""

    def test_clean_compliant_strategies_report_zero_issues(self, tmp_path: Path) -> None:
        _write_strategy(
            tmp_path / "wiki" / "strategies" / "locations" / "emea.md",
            {
                "type": "strategy-location",
                "title": "EMEA",
                "regions": ["EMEA", "Europe"],
                "aliases": ["emea", "europe"],
                "is_fallback": True,
                "max_pages": 2,
                "page_limit_mode": "preferred",
                "section_order": ["summary", "skills", "experience", "education", "languages"],
                "pdf_template": "templates/base.css",
            },
        )
        _write_strategy(
            tmp_path / "wiki" / "strategies" / "tracks" / "ic.md",
            {
                "type": "strategy-track",
                "title": "IC",
                "career_stream": "professional_ic",
                "career_levels": ["senior"],
                "org_culture": "corporate",
                "concurrent_role_policy": "primary_focus",
            },
        )

        report = run_kb_fix(tmp_path, dry_run=True, non_interactive=True)

        assert report.unresolved_count == 0
        assert all(not m.has_structural_changes and not m.matching_review_keys for m in report.migrations)

    def test_format_kb_fix_report_and_interactive_validation_paths(self, tmp_path: Path) -> None:
        _write_strategy(
            tmp_path / "wiki" / "strategies" / "locations" / "spain.md",
            {"type": "strategy", "title": "Spain", "region": "Spain"},
        )
        _write_strategy(
            tmp_path / "wiki" / "strategies" / "tracks" / "lead.md",
            {"type": "strategy", "title": "Lead Track"},
        )

        dry_report = run_kb_fix(tmp_path, dry_run=True, non_interactive=True)
        rendered = format_kb_fix_report(dry_report, dry_run=True)
        assert "kb-fix DRY-RUN report" in rendered
        assert "spain.md" in rendered
        assert "Missing required policy keys" in rendered
        assert "Matching-affecting review required: aliases" in rendered

        answers = iter([
            "2",
            "preferred",
            "summary, skills, experience, education",
            "templates/base.css",
            "false",
            "spain, es",
            "corporate",
            "primary_focus",
            "professional_ic",
            "senior, lead_principal",
        ])
        applied = run_kb_fix(
            tmp_path,
            dry_run=False,
            non_interactive=False,
            input_fn=lambda _prompt: next(answers),
        )
        assert applied.written_count == 2
        assert applied.unresolved_count == 0
        assert "kb-fix migration report" in format_kb_fix_report(applied, dry_run=False)

    def test_interactive_rejects_invalid_max_pages_and_is_fallback(self, tmp_path: Path) -> None:
        _write_strategy(
            tmp_path / "wiki" / "strategies" / "locations" / "italy.md",
            {"type": "strategy-location", "title": "Italy", "regions": ["Italy"], "aliases": ["italy"]},
        )
        with pytest.raises(ValueError, match="positive integer"):
            run_kb_fix(tmp_path, dry_run=False, non_interactive=False, input_fn=lambda _p: "0")

        answers = iter(["2", "preferred", "summary, experience", "templates/base.css", "maybe"])
        with pytest.raises(ValueError, match="is_fallback"):
            run_kb_fix(tmp_path, dry_run=False, non_interactive=False, input_fn=lambda _p: next(answers))
