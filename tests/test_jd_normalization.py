"""Red-first unit tests for JD normalization, distilled-body extraction, and dossier persistence."""

import argparse
from pathlib import Path
import re

import yaml

from generate_cv_output import save_outputs
from generation.jd_normalizer import build_normalized_jd_markdown, extract_distilled_jd_body


def test_extract_distilled_jd_body_strips_frontmatter_and_raw_section() -> None:
    """Distilled extractor removes YAML frontmatter and ## Raw Job Description noise."""
    normalized_md = (
        "---\n"
        "type: job-description\n"
        "title: Staff Platform Engineer\n"
        "company: Ashby\n"
        "---\n\n"
        "## Role Overview\n"
        "Staff Platform Engineer focused on reliability and Postgres.\n\n"
        "## Required Qualifications (Essential)\n"
        "- PostgreSQL operations\n\n"
        "## Raw Job Description\n"
        "NOISY_SLACK_QUOTE_AND_PITCH_TEXT\n"
    )
    distilled = extract_distilled_jd_body(normalized_md)
    assert "type: job-description" not in distilled
    assert "Staff Platform Engineer focused on reliability and Postgres." in distilled
    assert "PostgreSQL operations" in distilled
    assert "NOISY_SLACK_QUOTE_AND_PITCH_TEXT" not in distilled

    raw_txt = "Plain text job description without frontmatter."
    assert extract_distilled_jd_body(raw_txt) == raw_txt


def test_build_normalized_jd_markdown_produces_valid_frontmatter_and_raw_archive() -> None:
    """Normalized JD Markdown includes structured YAML frontmatter, requirements, and verbatim raw JD."""
    raw_jd = "Ashby\nStaff Platform Engineer - EU\nRemote - European Union\nBuild paved roads."
    state = {
        "target_role": "Staff Platform Engineer",
        "target_employer_name": "Ashby",
        "target_organization_slug": "ashby",
        "target_locations": ["European Union", "Netherlands"],
        "work_mode": "remote",
        "host_country": None,
        "career_stream": "professional_ic",
        "career_level": "lead_principal",
        "target_region": "emea",
        "target_track": "staff-principal",
        "primary_keywords": ["PostgreSQL", "AWS", "Kubernetes"],
        "target_persona": "Hands-on Staff Platform Engineer.",
        "requirements": [
            {"id": "req-1", "text": "PostgreSQL performance tuning", "priority": "essential"},
            {"id": "req-2", "text": "Kubernetes debugging", "priority": "supporting"},
        ],
    }
    md = build_normalized_jd_markdown(raw_jd, state, source_file="jd/ashby-staff-platform-engineer.txt")
    fm_match = re.match(r"^---\n(.*?)\n---\n", md, re.DOTALL)
    assert fm_match is not None
    fm = yaml.safe_load(fm_match.group(1))
    assert fm["type"] == "job-description"
    assert fm["title"] == "Staff Platform Engineer"
    assert fm["company"] == "Ashby"
    assert fm["organization_slug"] == "ashby"
    assert fm["work_mode"] == "remote"
    assert fm["suggested_track"] == "staff-principal"
    assert fm["source_file"] == "jd/ashby-staff-platform-engineer.txt"
    assert "PostgreSQL performance tuning" in md
    assert "Kubernetes debugging" in md
    assert "## Raw Job Description\n\nAshby\nStaff Platform Engineer - EU" in md


def test_save_outputs_writes_normalized_jd_to_dossier_not_output_dir(tmp_path: Path, monkeypatch) -> None:
    """save_outputs writes jd.md to the wiki dossier and keeps only the CV in the output dir."""
    import generate_cv_output

    monkeypatch.setattr(generate_cv_output, "validate_path", lambda p: Path(p))
    out_file = tmp_path / "out" / "ashby_cv.md"
    dossier_cv = tmp_path / "wiki" / "applications" / "ashby" / "2026-12-23-staff-platform" / "cv.md"
    args = argparse.Namespace(jd="jd/ashby.txt", out=str(out_file))
    state = {
        "job_description_raw": "Ashby raw JD text.",
        "job_description": "Ashby raw JD text.",
        "target_role": "Staff Platform Engineer",
        "target_employer_name": "Ashby",
        "target_organization_slug": "ashby",
        "evidence_validation": {"status": "role_bullet_provenance_passed"},
        "hr_review_critique": "Looks strong.",
        "selection_manifest": {"selected_evidence": []},
    }
    saved = save_outputs(args, "# CV", state, dossier_cv, "synthesis")
    assert saved == out_file
    assert not out_file.with_name("ashby_cv_jd.md").exists()
    assert not out_file.with_name("ashby_cv_hr_review.md").exists()
    assert not out_file.with_name("ashby_cv_selection_manifest.json").exists()

    jd_archive = dossier_cv.parent / "jd.md"
    assert jd_archive.exists()
    content = jd_archive.read_text(encoding="utf-8")
    assert "type: job-description" in content
    assert "Ashby raw JD text." in content
    assert (dossier_cv.parent / "hr_review.md").exists()
    assert (dossier_cv.parent / "selection_manifest.json").exists()
