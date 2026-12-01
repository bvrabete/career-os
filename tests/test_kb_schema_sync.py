"""Unit tests for non-destructive, idempotent vault schema & strategy frontmatter sync."""

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

import kb_cleanup
from kb_schema_sync import sync_wiki_schema


def _seed_legacy_vault(vault: Path) -> None:
    """Create a legacy llm-wiki vault with outdated frontmatter, Unicode dashes, and custom user prose."""
    loc_dir = vault / "wiki" / "strategies" / "locations"
    track_dir = vault / "wiki" / "strategies" / "tracks"
    loc_dir.mkdir(parents=True)
    track_dir.mkdir(parents=True)

    (vault / "schema.md").write_text("# Old Schema\n", encoding="utf-8")
    (loc_dir / "ireland.md").write_text(
        "---\n"
        "type: strategy\n"
        'title: "Ireland Strategy"\n'
        "region: [Ireland, UK]\n"
        "max_pages: 3\n"
        "---\n\n"
        "# Ireland Strategy\n"
        "- My custom note: Personal Profile \u2192 Experience.\n"
        '- Use dates like "Apr 2024 \u2013 Present".\n',
        encoding="utf-8",
    )
    (loc_dir / "custom-france.md").write_text(
        "---\n"
        "type: strategy\n"
        'title: "France Custom"\n'
        "region: [France, Paris]\n"
        "---\n\n"
        "# France Custom\n"
        "- Keep my bespoke French CV rules intact.\n",
        encoding="utf-8",
    )
    (track_dir / "executive.md").write_text(
        "---\n"
        "type: strategy-track\n"
        'title: "Executive Leadership Track"\n'
        "org_culture: corporate\n"
        "---\n\n"
        "# Executive Leadership Track\n"
        "- My bespoke executive directive.\n",
        encoding="utf-8",
    )


def test_sync_wiki_schema_dry_run_does_not_modify_files(tmp_path: Path) -> None:
    """Dry-run mode reports pending updates without modifying any vault files."""
    _seed_legacy_vault(tmp_path)
    original_ireland = (tmp_path / "wiki" / "strategies" / "locations" / "ireland.md").read_text(encoding="utf-8")

    stats = sync_wiki_schema(tmp_path, dry_run=True)
    assert stats["schema_updated"] == 1
    assert stats["strategies_updated"] == 3
    assert (tmp_path / "wiki" / "strategies" / "locations" / "ireland.md").read_text(encoding="utf-8") == original_ireland


def test_sync_wiki_schema_upgrades_frontmatter_preserves_prose_and_is_idempotent(tmp_path: Path) -> None:
    """Live sync upgrades legacy frontmatter & ASCII, preserves custom user prose, and is idempotent."""
    _seed_legacy_vault(tmp_path)

    first = sync_wiki_schema(tmp_path, dry_run=False)
    assert first["schema_updated"] == 1
    assert first["strategies_updated"] == 3

    ireland_text = (tmp_path / "wiki" / "strategies" / "locations" / "ireland.md").read_text(encoding="utf-8")
    assert all(ord(c) < 128 for c in ireland_text)
    assert "My custom note: Personal Profile -> Experience." in ireland_text
    assert '"Apr 2024 - Present"' in ireland_text
    ireland_fm = yaml.safe_load(ireland_text.split("---")[1])
    assert ireland_fm["type"] == "strategy-location"
    assert ireland_fm["regions"] == ["Ireland", "UK"]
    assert "aliases" in ireland_fm
    assert "is_fallback" in ireland_fm

    france_text = (tmp_path / "wiki" / "strategies" / "locations" / "custom-france.md").read_text(encoding="utf-8")
    assert "Keep my bespoke French CV rules intact." in france_text
    france_fm = yaml.safe_load(france_text.split("---")[1])
    assert france_fm["type"] == "strategy-location"
    assert france_fm["regions"] == ["France", "Paris"]

    exec_text = (tmp_path / "wiki" / "strategies" / "tracks" / "executive.md").read_text(encoding="utf-8")
    assert "My bespoke executive directive." in exec_text
    exec_fm = yaml.safe_load(exec_text.split("---")[1])
    assert exec_fm["career_stream"] == "executive"
    assert isinstance(exec_fm["career_levels"], list)

    # Idempotent on second run
    second = sync_wiki_schema(tmp_path, dry_run=False)
    assert second["schema_updated"] == 0
    assert second["strategies_updated"] == 0
    assert second["strategies_unchanged"] == 3


def test_kb_cleanup_flagless_prints_help_without_running_llm_rewrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Running kb-cleanup without an explicit action flag must print help and never invoke run_cleanup()."""
    monkeypatch.setattr("sys.argv", ["kb-cleanup", "--wiki-dir", str(tmp_path), "--dry-run"])
    with patch("kb_cleanup.run_cleanup") as mock_cleanup:
        kb_cleanup.main()
        mock_cleanup.assert_not_called()
    captured = capsys.readouterr()
    assert "--consolidate-experiences" in captured.out
    assert "--sync-schema" in captured.out


def test_kb_cleanup_consolidate_experiences_explicit_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Passing --consolidate-experiences explicitly dispatches to run_cleanup()."""
    monkeypatch.setattr(
        "sys.argv", ["kb-cleanup", "--wiki-dir", str(tmp_path), "--consolidate-experiences", "--dry-run"]
    )
    with patch("kb_cleanup.run_cleanup") as mock_cleanup:
        kb_cleanup.main()
        mock_cleanup.assert_called_once_with(tmp_path, dry_run=True)
