"""Tests for short kebab-case path slugs, nested application dossiers, and kb-cleanup dossier migration."""

from pathlib import Path
from unittest.mock import patch

from generate_cv import _resolve_synthesis_path
from kb_cleanup import migrate_application_dossiers
from utils import slugify_path_segment


class TestApplicationDossiers:
    """Verify Windows-safe path slugging, nested dossier layout, and legacy migration."""

    def test_slugify_path_segment_hygiene_and_truncation(self) -> None:
        assert slugify_path_segment("  Senior Software Engineer - Cloud Partner Integrations  ", max_len=36) == (
            "senior-software-engineer-cloud"
        )
        assert slugify_path_segment("ACME__Inc._-_Cloud  ", max_len=24) == "acme-inc-cloud"
        assert slugify_path_segment("Role___With---Mixed_-Separators_ ", max_len=40) == "role-with-mixed-separators"
        assert slugify_path_segment("   ___---   ", fallback="unknown-role") == "unknown-role"

    def test_resolve_synthesis_path_nested_and_reuse(self, tmp_path: Path) -> None:
        with patch("generate_cv.get_wiki_dir", return_value=tmp_path):
            cv_path, created = _resolve_synthesis_path("acme", "senior-software-engineer-cloud", "2026-11-25")
            assert cv_path == tmp_path / "applications" / "acme" / "2026-11-25-senior-software-engineer-cloud" / "cv.md"
            assert created == "2026-11-25"

            cv_path.write_text("---\nstatus: Generated\ncreated: 2026-11-25\n---\n# Draft\n", encoding="utf-8")
            reused_path, reused_created = _resolve_synthesis_path(
                "acme", "senior-software-engineer-cloud", "2026-11-28"
            )
            assert reused_path == cv_path
            assert reused_created == "2026-11-25"

    def test_migrate_application_dossiers(self, tmp_path: Path) -> None:
        apps_dir = tmp_path / "applications"
        old_dir = apps_dir / "2026-11-25-acme-senior_swe_cloud"
        old_dir.mkdir(parents=True)
        old_cv = old_dir / "synthesis-cv-acme-senior_swe_cloud-2026-11-25.md"
        old_cv.write_text(
            "---\ntype: synthesis\ntarget_organization: '[[acme]]'\n"
            "target_role: 'Senior Software Engineer - Cloud Partner Integrations'\ncreated: 2026-11-25\n---\n# CV\n",
            encoding="utf-8",
        )
        (old_dir / "Tailored_CV.md").write_text("# Duplicate\n", encoding="utf-8")
        (old_dir / "jd.md").write_text("# JD\n", encoding="utf-8")

        crm_file = apps_dir / "applications.yaml"
        crm_file.write_text(
            f"applications:\n- cv_file: applications/{old_dir.name}/{old_cv.name}\n",
            encoding="utf-8",
        )

        stats = migrate_application_dossiers(tmp_path, dry_run=False)
        assert stats["dossiers_migrated"] == 1
        new_dir = apps_dir / "acme" / "2026-11-25-senior-software-engineer-cloud"
        assert (new_dir / "cv.md").exists()
        assert (new_dir / "jd.md").exists()
        assert not (new_dir / "Tailored_CV.md").exists()
        assert not old_dir.exists()
        assert "applications/acme/2026-11-25-senior-software-engineer-cloud/cv.md" in crm_file.read_text(
            encoding="utf-8"
        )
