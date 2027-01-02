"""Offline unit tests for the Milestone 4A-Prep canonical wiki validator (`kb-validate`)."""

from pathlib import Path
from typing import Any

import yaml

from kb_validate import (
    format_validation_report,
    validate_role_bundle_inputs,
    validate_wiki_inputs,
)
from schemas.wiki_input_models import compute_markdown_body_sha256


def _write_md(path: Path, frontmatter: dict[str, Any], body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fm_yaml = yaml.safe_dump(frontmatter, sort_keys=False).strip()
    path.write_text(f"---\n{fm_yaml}\n---\n\n{body.lstrip()}", encoding="utf-8")
    return path


def _write_valid_experience(
    wiki_dir: Path,
    slug: str = "acme-lead-engineer",
    start: str = "2020-01-01",
    end: str = "2023-06-01",
    case_studies: list[str] | None = None,
    projects: list[str] | None = None,
    patents: list[str] | None = None,
    publications: list[str] | None = None,
) -> Path:
    return _write_md(
        wiki_dir / "wiki" / "experiences" / f"{slug}.md",
        {
            "type": "experience",
            "title": "Lead Engineer at Acme",
            "organization": "[[acme]]",
            "dates": {"start": start, "end": end},
            "employment_type": "Permanent",
            "case_studies": case_studies or [],
            "projects": projects or [],
            "patents": patents or [],
            "publications": publications or [],
            "sources": ["cv-2025.pdf"],
        },
        "# Lead Engineer at Acme\n\n## Context\nPlatform engineering role.\n",
    )


class TestKbValidate:
    """Comprehensive tests for Milestone 4A-Prep schema, body, tag, date, link, and scope validation."""

    def test_valid_zero_study_experience_passes(self, tmp_path: Path) -> None:
        _write_valid_experience(tmp_path)
        report = validate_wiki_inputs(tmp_path)
        assert report.is_valid
        assert report.checked_files == 1
        assert "PASSED" in format_validation_report(report)

    def test_valid_candidate_attributed_and_system_context_case_studies_pass(self, tmp_path: Path) -> None:
        _write_valid_experience(
            tmp_path,
            case_studies=["[[acme-migration]]", "[[acme-gateway-overview]]"],
        )
        _write_md(
            tmp_path / "wiki" / "case-studies" / "acme-migration.md",
            {
                "type": "case_study",
                "title": "Platform Migration",
                "organization": "[[acme]]",
                "related_experience": "[[acme-lead-engineer]]",
                "dates": {"start": "2019-01-01", "end": "2024-06-01"},
                "contribution_dates": {"start": "2020-06-01", "end": "2023-01-01"},
                "delivery_status": "mixed",
                "status_notes": "Core API cutover delivered; legacy dashboards remain in progress.",
                "candidate_attribution": "shared_contributor",
                "skills": ["kubernetes", "python"],
                "sources": ["migration-report.md"],
            },
            (
                "# Platform Migration\n\n"
                "## Context & System Overview\nLegacy VM estate moved to Kubernetes.\n\n"
                "## Candidate Contributions\n"
                "- [status: delivered] [attribution: candidate_personal] Authored Helm chart templates.\n"
                "  - Sub-detail inheriting parent bullet tags.\n"
                "- [status: in_progress] [attribution: shared_or_team] Coordinated dashboard cutover.\n\n"
                "## Quantified Impact & Results\n"
                "- [status: delivered] Migrated 20 production APIs.\n\n"
                "## Team, Partner & Limitations\nPartner team handled UI tests.\n"
            ),
        )

        sys_body = "# Gateway Overview\n\n## Context & System Overview\nEnterprise API gateway topology.\n"
        _write_md(
            tmp_path / "wiki" / "case-studies" / "acme-gateway-overview.md",
            {
                "type": "case_study",
                "title": "Gateway Overview",
                "organization": "[[acme]]",
                "related_experience": "[[acme-lead-engineer]]",
                "dates": {"start": "2021-01-01", "end": "2023-01-01"},
                "delivery_status": "delivered",
                "candidate_attribution": "system_context_only",
                "context_card": {
                    "summary": "Enterprise API gateway architecture overview.",
                    "domains": ["api-gateway"],
                    "key_systems": ["Apigee X"],
                    "scale_metrics": [],
                    "limitations": ["System architecture reference only."],
                    "body_sha256": compute_markdown_body_sha256(sys_body),
                },
                "skills": ["api-gateway"],
                "sources": ["gateway-overview.md"],
            },
            sys_body,
        )

        report = validate_wiki_inputs(tmp_path)
        assert report.is_valid, format_validation_report(report)
        assert report.warnings == []

    def test_unknown_status_and_attribution_allowed_without_forcing_candidate_contributions(
        self, tmp_path: Path
    ) -> None:
        _write_valid_experience(tmp_path, case_studies=["[[acme-legacy]]"])
        _write_md(
            tmp_path / "wiki" / "case-studies" / "acme-legacy.md",
            {
                "type": "case_study",
                "title": "Legacy Study",
                "organization": "[[acme]]",
                "related_experience": "[[acme-lead-engineer]]",
                "dates": {"start": "2018-01-01", "end": "2025-01-01"},
                "delivery_status": "unknown",
                "status_notes": "Source deck does not confirm final rollout completion.",
                "candidate_attribution": "unknown",
                "attribution_notes": "Source lists team deliverable without naming individual authors.",
                "skills": ["cloud"],
                "sources": ["legacy-deck.pdf"],
            },
            (
                "# Legacy Study\n\n"
                "## Context & System Overview\nOverview from archived deck.\n\n"
                "## Team, Partner & Limitations\nAuthor attribution not recorded in source.\n"
            ),
        )
        report = validate_wiki_inputs(tmp_path)
        assert report.is_valid, format_validation_report(report)
        # Omitted contribution_dates while initiative extends beyond tenure -> warning only, never error
        assert any(w.rule_code == "UNRECORDED_CONTRIBUTION_DATES" for w in report.warnings)

    def test_stale_context_card_and_untagged_paragraph_and_bullet_fail(self, tmp_path: Path) -> None:
        _write_valid_experience(tmp_path, case_studies=["[[acme-stale]]", "[[acme-untagged]]"])
        _write_md(
            tmp_path / "wiki" / "case-studies" / "acme-stale.md",
            {
                "type": "case_study",
                "title": "Stale Card",
                "organization": "[[acme]]",
                "related_experience": "[[acme-lead-engineer]]",
                "dates": {"start": "2021-01-01", "end": "2022-01-01"},
                "delivery_status": "delivered",
                "candidate_attribution": "system_context_only",
                "context_card": {
                    "summary": "Summary.",
                    "domains": ["cloud"],
                    "key_systems": [],
                    "scale_metrics": [],
                    "limitations": [],
                    "body_sha256": "0" * 64,
                },
                "skills": ["cloud"],
                "sources": ["doc.md"],
            },
            "# Stale Card\n\n## Context & System Overview\nEdited body text.\n",
        )
        _write_md(
            tmp_path / "wiki" / "case-studies" / "acme-untagged.md",
            {
                "type": "case_study",
                "title": "Untagged Mixed",
                "organization": "[[acme]]",
                "related_experience": "[[acme-lead-engineer]]",
                "dates": {"start": "2021-01-01", "end": "2022-01-01"},
                "delivery_status": "mixed",
                "status_notes": "Mixed rollout.",
                "candidate_attribution": "shared_contributor",
                "skills": ["python"],
                "sources": ["doc.md"],
            },
            (
                "# Untagged Mixed\n\n"
                "## Context & System Overview\nContext.\n\n"
                "## Candidate Contributions\n"
                "An untagged prose paragraph describing work.\n\n"
                "- Untagged bullet item.\n\n"
                "## Quantified Impact & Results\n"
                "- [status: delivered] Tagged metric.\n\n"
                "## Team, Partner & Limitations\nShared team.\n"
            ),
        )
        report = validate_wiki_inputs(tmp_path)
        codes = [e.rule_code for e in report.errors]
        assert "STALE_CONTEXT_CARD" in codes
        assert codes.count("MISSING_ITEM_STATUS_TAG") == 2
        assert codes.count("MISSING_ITEM_ATTRIBUTION_TAG") == 2

    def test_patent_post_employment_grant_and_id_matching_passes_while_inverted_dates_fail(
        self, tmp_path: Path
    ) -> None:
        _write_valid_experience(tmp_path, patents=["[[US-12133150-B2]]", "[[US-99999999-B2]]"])
        _write_md(
            tmp_path / "wiki" / "patents" / "patent-us-12133150-b2.md",
            {
                "type": "patent",
                "title": "Adaptive Bandwidth Reduction",
                "id": "US-12133150-B2",
                "inventors": ["Alex Example"],
                "organization": "[[acme]]",
                "tenure": "[[acme-lead-engineer]]",
                "filed": "2021-12-26",
                "granted": "2029-10-29",
                "sources": ["google-patents.pdf"],
            },
            "# Adaptive Bandwidth Reduction\n",
        )
        _write_md(
            tmp_path / "wiki" / "patents" / "patent-us-99999999-b2.md",
            {
                "type": "patent",
                "title": "Bad Date Order Patent",
                "id": "US-99999999-B2",
                "inventors": ["Alex Example"],
                "organization": "[[acme]]",
                "tenure": "[[acme-lead-engineer]]",
                "filed": "2025-01-01",
                "granted": "2024-01-01",
                "sources": ["google-patents.pdf"],
            },
            "# Bad Date Order Patent\n",
        )
        report = validate_wiki_inputs(tmp_path)
        assert not any("12133150" in e.file_path for e in report.errors)
        assert any("99999999" in e.file_path and e.rule_code == "SCHEMA_ERROR" for e in report.errors)

    def test_project_lifespan_vs_contribution_dates_and_multi_role_tenure_scopes(self, tmp_path: Path) -> None:
        _write_valid_experience(
            tmp_path, slug="role-a", start="2013-07-01", end="2017-07-01", projects=["[[shared-proj]]"]
        )
        _write_valid_experience(
            tmp_path, slug="role-b", start="2017-07-01", end="2020-03-01", projects=["[[shared-proj]]"]
        )
        _write_md(
            tmp_path / "wiki" / "projects" / "shared-proj.md",
            {
                "type": "project",
                "title": "Cross Tenure Platform",
                "project_nature": "enterprise_initiative",
                "status": "completed",
                "tenures": ["[[role-a]]", "[[role-b]]"],
                "dates": {"start": "2012-01-01", "end": "2024-01-01"},
                "tenure_scopes": [
                    {
                        "experience": "[[role-a]]",
                        "contribution_dates": {"start": "2014-01-01", "end": "2017-06-01"},
                        "candidate_attribution": "lead_or_architect",
                        "summary": "Initial architecture at Role A.",
                    },
                    {
                        "experience": "[[role-b]]",
                        "contribution_dates": None,
                        "candidate_attribution": "primary_author",
                        "summary": "Commercial expansion at Role B.",
                    },
                ],
                "sources": ["dossier.md"],
            },
            (
                "# Cross Tenure Platform\n\n"
                "## Overview [tenure: shared]\nShared overview.\n\n"
                "### Phase A [tenure: role-a]\n- Built initial architecture.\n\n"
                "### Phase B [tenure: role-b]\n- Scaled commercially.\n"
            ),
        )
        assert validate_wiki_inputs(tmp_path).is_valid

        # Multi-tenure project with untagged block and invalid tenure slug must fail
        _write_md(
            tmp_path / "wiki" / "projects" / "shared-proj.md",
            {
                "type": "project",
                "title": "Cross Tenure Platform",
                "project_nature": "enterprise_initiative",
                "status": "completed",
                "tenures": ["[[role-a]]", "[[role-b]]"],
                "dates": {"start": "2012-01-01", "end": "2024-01-01"},
                "tenure_scopes": [
                    {
                        "experience": "[[role-a]]",
                        "contribution_dates": {"start": "2014-01-01", "end": "2017-06-01"},
                        "candidate_attribution": "lead_or_architect",
                        "summary": "Initial architecture at Role A.",
                    },
                    {
                        "experience": "[[role-b]]",
                        "contribution_dates": None,
                        "candidate_attribution": "primary_author",
                        "summary": "Commercial expansion at Role B.",
                    },
                ],
                "sources": ["dossier.md"],
            },
            (
                "# Cross Tenure Platform\n\n"
                "## Untagged Section\nMissing tenure tag.\n\n"
                "### Bad Tag [tenure: nonexistent-role]\n- Invalid slug.\n"
            ),
        )
        bad_tenure_report = validate_wiki_inputs(tmp_path)
        bad_codes = {e.rule_code for e in bad_tenure_report.errors}
        assert "MISSING_ITEM_TENURE_TAG" in bad_codes
        assert "INVALID_TENURE_TAG" in bad_codes

        # Now declare a conflicting contribution_dates outside role-a's tenure -> must fail!
        _write_md(
            tmp_path / "wiki" / "projects" / "shared-proj.md",
            {
                "type": "project",
                "title": "Cross Tenure Platform",
                "project_nature": "enterprise_initiative",
                "status": "completed",
                "tenures": ["[[role-a]]", "[[role-b]]"],
                "dates": {"start": "2012-01-01", "end": "2024-01-01"},
                "tenure_scopes": [
                    {
                        "experience": "[[role-a]]",
                        "contribution_dates": {"start": "2010-01-01", "end": "2017-06-01"},
                        "candidate_attribution": "lead_or_architect",
                        "summary": "Conflict.",
                    },
                    {
                        "experience": "[[role-b]]",
                        "candidate_attribution": "primary_author",
                        "summary": "Role B.",
                    },
                ],
                "sources": ["dossier.md"],
            },
            "# Cross Tenure Platform\n",
        )
        bad_report = validate_wiki_inputs(tmp_path)
        assert any(e.rule_code == "CONTRIBUTION_DATE_MISMATCH" for e in bad_report.errors)

    def test_role_bundle_scope_isolates_unrelated_vault_errors_and_flags_orphan_forward_link(
        self, tmp_path: Path
    ) -> None:
        _write_valid_experience(tmp_path, slug="clean-role")
        _write_valid_experience(
            tmp_path,
            slug="broken-role",
            case_studies=["[[missing-study]]", "[[unrelated-study]]"],
        )
        _write_md(
            tmp_path / "wiki" / "case-studies" / "unrelated-study.md",
            {
                "type": "case_study",
                "title": "Unrelated",
                "organization": "[[acme]]",
                "related_experience": "[[clean-role]]",
                "dates": {"start": "2021-01-01", "end": "2022-01-01"},
                "delivery_status": "delivered",
                "candidate_attribution": "system_context_only",
                "context_card": {
                    "summary": "Overview.",
                    "domains": ["cloud"],
                    "key_systems": [],
                    "scale_metrics": [],
                    "limitations": [],
                    "body_sha256": compute_markdown_body_sha256("## Context & System Overview\nText."),
                },
                "skills": ["cloud"],
                "sources": ["doc.md"],
            },
            "## Context & System Overview\nText.",
        )

        # Clean role has UNSYNCED_EXPERIENCE_INDEX because unrelated-study declares clean-role;
        # add another genuinely isolated role to confirm isolation!
        _write_valid_experience(tmp_path, slug="isolated-clean-role")
        isolated_report = validate_role_bundle_inputs(tmp_path, "isolated-clean-role")
        assert isolated_report.is_valid

        broken_report = validate_role_bundle_inputs(tmp_path, "broken-role")
        codes = {e.rule_code for e in broken_report.errors}
        assert "BROKEN_FORWARD_LINK" in codes
        assert "ORPHAN_FORWARD_LINK" in codes

        missing_report = validate_role_bundle_inputs(tmp_path, "does-not-exist")
        assert any(e.rule_code == "MISSING_ROLE_FILE" for e in missing_report.errors)

        nonexistent_wiki = validate_wiki_inputs(tmp_path / "no-such-wiki")
        assert not nonexistent_wiki.is_valid
        assert any(e.rule_code == "MISSING_WIKI_DIR" for e in nonexistent_wiki.errors)

    def test_trademark_symbols_flagged_by_kb_validate(self, tmp_path: Path) -> None:
        _write_md(
            tmp_path / "wiki" / "experiences" / "tm-role.md",
            {
                "type": "experience",
                "title": "Lead Engineer at Acme",
                "organization": "[[acme]]",
                "dates": {"start": "2020-01-01", "end": "2023-06-01"},
                "employment_type": "Permanent",
                "sources": ["cv-2025.pdf"],
            },
            "## Context\nBuilt Intel® SunsetPass with RealSense™.",
        )
        report = validate_wiki_inputs(tmp_path)
        assert not report.is_valid
        assert any(e.rule_code == "TRADEMARK_SYMBOL_IN_WIKI" for e in report.errors)
