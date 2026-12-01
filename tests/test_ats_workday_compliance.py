"""Automated Workday & ATS compliance test suite for rendered Markdown and DOCX CVs."""

from pathlib import Path
import re

from docx import Document

from docx_generator import generate_docx
from generation.cv_renderer import render_ats_markdown
from schemas.cv_models import (
    ContactHeader,
    CVRoleEntry,
    EducationItem,
    LanguageItem,
    SkillCategory,
    StructuredCVDocument,
)
from utils import sanitize_ats_ascii

WORKDAY_DATE_RANGE_RE = re.compile(
    r"^(?:[A-Z][a-z]{2}\s+)?\d{4}\s-\s(?:Present|(?:[A-Z][a-z]{2}\s+)?\d{4})$"
)


def _build_adversarial_cv() -> StructuredCVDocument:
    """Build a CV containing Unicode traps, comma-heavy titles, and multi-tenure roles."""
    return StructuredCVDocument(
        contact=ContactHeader(
            full_name="Alex Popescu",
            location="Timi\u0219oara, Romania",
            phone="+40\u00a0721\u00a0000\u00a0000",
            email="alex@example.com",
            linkedin_url="linkedin.com/in/alexpopescu",
        ),
        professional_summary=(
            "Engineering leader delivering \u20ac12M\u2013\u20ac15M cloud programs\u2014focused on "
            "\u201czero-downtime\u201d migrations and \u00a34M cost savings\u2026"
        ),
        skill_categories=[
            SkillCategory(category="Cloud & Platform", skills=["AWS", "Kubernetes", "Terraform"]),
        ],
        experience_roles=[
            CVRoleEntry(
                title="Senior Software Engineering Manager, AI & Platform Transformation",
                organization="Virgin Media",
                location="Limerick, Ireland",
                dates_display="Apr 2024 \u2013 Present",
                employment_type="Permanent",
                scope_summary="Led platform modernization across 45 engineers.",
                bullets=[
                    "Reduced infrastructure spend by \u20ac1.8M annually via FinOps automation.",
                    "Delivered 99.99% availability across tier-1 customer APIs.",
                ],
                technologies=["Kubernetes", "AWS", "Python"],
            ),
            CVRoleEntry(
                title="Principal Cloud Architect, Distributed Systems",
                organization="Intel Corporation",
                location="Shannon, Ireland",
                dates_display="Sep 2017 \u2014 Mar 2024",
                employment_type="Contract",
                bullets=[
                    "Architected multi-region telemetry pipelines handling 2M events/sec.",
                ],
                technologies=["Go", "Kafka", "Terraform"],
            ),
        ],
        earlier_career_roles=[
            CVRoleEntry(
                title="Senior Software Engineer",
                organization="Berg Computers",
                location="Timi\u0219oara, Romania",
                dates_display="2012 to 2017",
                employment_type="Permanent",
                bullets=["Engineered enterprise ERP integrations."],
            ),
        ],
        education=[
            EducationItem(
                degree="MSc in Artificial Intelligence",
                institution="Politehnica University of Timi\u0219oara",
                location="Romania",
                year="2024",
            ),
        ],
        languages=[
            LanguageItem(language="English", proficiency="Proficient", cefr="C2"),
        ],
    )


def _simulate_workday_markdown_parser(md_text: str) -> list[tuple[str, str, str, str]]:
    """Deterministic Workday-like state machine extracting (title, company, start, end) from Markdown."""
    in_experience = False
    lines = md_text.splitlines()
    extracted: list[tuple[str, str, str, str]] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("## "):
            in_experience = line[3:].strip().lower() == "work experience"
        elif in_experience and line.startswith("### "):
            title = line[4:].strip()
            meta_line = lines[i + 1].strip() if i + 1 < len(lines) else ""
            parts = [p.strip().strip("*") for p in meta_line.split("|")]
            company = parts[0] if parts else ""
            date_part = next((p for p in parts[1:] if WORKDAY_DATE_RANGE_RE.match(p)), "")
            start_dt, end_dt = (date_part.split(" - ", 1) if " - " in date_part else ("", ""))
            extracted.append((title, company, start_dt, end_dt))
        i += 1
    return extracted


def _simulate_workday_docx_parser(doc: Document) -> list[tuple[str, str, str, str]]:
    """Deterministic Workday-like state machine extracting (title, company, start, end) from DOCX XML styles."""
    in_experience = False
    paragraphs = doc.paragraphs
    extracted: list[tuple[str, str, str, str]] = []
    for idx, para in enumerate(paragraphs):
        style_name = getattr(para.style, "name", "")
        text = para.text.strip()
        if style_name == "Heading 2":
            in_experience = text.lower() == "work experience"
        elif in_experience and style_name == "Heading 3":
            title = text
            meta_text = paragraphs[idx + 1].text.strip() if idx + 1 < len(paragraphs) else ""
            parts = [p.strip() for p in meta_text.split("|")]
            company = parts[0] if parts else ""
            date_part = next((p for p in parts[1:] if WORKDAY_DATE_RANGE_RE.match(p)), "")
            start_dt, end_dt = (date_part.split(" - ", 1) if " - " in date_part else ("", ""))
            extracted.append((title, company, start_dt, end_dt))
    return extracted


def test_invariant_1_strict_7bit_ascii_markdown_and_docx(tmp_path: Path) -> None:
    """Invariant 1: Zero non-ASCII characters (ord >= 128) in Markdown or DOCX text."""
    cv = _build_adversarial_cv()
    md = render_ats_markdown(cv)

    non_ascii_md = [ch for ch in md if ord(ch) >= 128]
    assert non_ascii_md == [], f"Found non-ASCII chars in Markdown: {non_ascii_md}"
    assert "Timisoara" in md
    assert "EUR 12M-EUR 15M" in md
    assert "GBP 4M" in md
    assert '"zero-downtime"' in md

    docx_path = tmp_path / "workday_cv.docx"
    assert generate_docx(md, str(docx_path), template="executive")
    doc = Document(str(docx_path))
    full_docx_text = "\n".join(p.text for p in doc.paragraphs)
    non_ascii_docx = [ch for ch in full_docx_text if ord(ch) >= 128]
    assert non_ascii_docx == [], f"Found non-ASCII chars in DOCX: {non_ascii_docx}"


def test_invariant_2_title_and_company_strictly_separated() -> None:
    """Invariant 2: Every ### heading contains pure Job Title only; next line starts with **Company** |."""
    md = render_ats_markdown(_build_adversarial_cv())
    lines = md.splitlines()
    h3_indices = [idx for idx, line in enumerate(lines) if line.startswith("### ")]
    assert len(h3_indices) == 3

    for idx in h3_indices:
        heading_text = lines[idx][4:]
        assert "\u2014" not in heading_text
        assert " | " not in heading_text
        meta_line = lines[idx + 1]
        assert meta_line.startswith("**") and "** | " in meta_line


def test_invariant_3_workday_ascii_date_ranges() -> None:
    """Invariant 3: Every role metadata line contains a strict ASCII date range matching Workday regex."""
    md = render_ats_markdown(_build_adversarial_cv())
    lines = md.splitlines()
    h3_indices = [idx for idx, line in enumerate(lines) if line.startswith("### ")]

    for idx in h3_indices:
        meta_parts = [p.strip().strip("*") for p in lines[idx + 1].split("|")]
        matching_dates = [p for p in meta_parts[1:] if WORKDAY_DATE_RANGE_RE.match(p)]
        assert len(matching_dates) == 1, f"Missing/invalid Workday ASCII date range in: {lines[idx + 1]}"


def test_invariant_4_docx_semantic_heading_hierarchy(tmp_path: Path) -> None:
    """Invariant 4: DOCX uses real Heading 1/2/3 XML styles and Heading 3 is bold, non-italic."""
    md = render_ats_markdown(_build_adversarial_cv())
    docx_path = tmp_path / "hierarchy_cv.docx"
    assert generate_docx(md, str(docx_path), template="base")

    doc = Document(str(docx_path))
    h1s = [p for p in doc.paragraphs if getattr(p.style, "name", None) == "Heading 1"]
    h2s = [p for p in doc.paragraphs if getattr(p.style, "name", None) == "Heading 2"]
    h3s = [p for p in doc.paragraphs if getattr(p.style, "name", None) == "Heading 3"]
    bullets = [p for p in doc.paragraphs if getattr(p.style, "name", None) == "List Bullet"]

    assert [p.text for p in h1s] == ["Alex Popescu"]
    assert "Work Experience" in [p.text for p in h2s]
    assert "Education" in [p.text for p in h2s]
    assert len(h3s) == 3
    for h3 in h3s:
        assert h3.runs[0].bold is True
        assert h3.runs[0].italic is not True
    assert len(bullets) >= 6


def test_invariant_5_simulated_workday_parser_extracts_all_roles(tmp_path: Path) -> None:
    """Invariant 5: Simulated Workday parser extracts 100% of (title, company, start, end) tuples."""
    md = render_ats_markdown(_build_adversarial_cv())
    docx_path = tmp_path / "simulated_workday.docx"
    assert generate_docx(md, str(docx_path), template="executive")
    doc = Document(str(docx_path))

    expected = [
        (
            "Senior Software Engineering Manager, AI & Platform Transformation",
            "Virgin Media",
            "Apr 2024",
            "Present",
        ),
        (
            "Principal Cloud Architect, Distributed Systems",
            "Intel Corporation",
            "Sep 2017",
            "Mar 2024",
        ),
        (
            "Senior Software Engineer",
            "Berg Computers",
            "2012",
            "2017",
        ),
    ]

    assert _simulate_workday_markdown_parser(md) == expected
    assert _simulate_workday_docx_parser(doc) == expected


def test_sanitize_ats_ascii_unit_edge_cases(tmp_path: Path) -> None:
    """Direct unit test for sanitize_ats_ascii edge cases including XML-illegal control chars."""
    assert sanitize_ats_ascii("") == ""
    assert sanitize_ats_ascii("Caf\u00e9 \u2014 \u20ac50\u00a0k") == "Cafe - EUR 50 k"
    assert sanitize_ats_ascii("\u2018Hello\u2019 \u201cWorld\u201d\u2026") == "'Hello' \"World\"..."
    assert sanitize_ats_ascii("Null\x00Bell\x07Form\x0cDel\x7f\tOK\nLine2") == "NullBellFormDel\tOK\nLine2"

    # End-to-end DOCX generation must succeed even when raw Markdown contains control characters
    dirty_md = "# Jane Doe\n\n## Work Experience\n### Engineer\n**Acme** | 2024 - Present\n- Reduced\x08 latency\x00 by 40%\x0c.\n"
    out_docx = tmp_path / "clean_ctrl.docx"
    assert generate_docx(dirty_md, str(out_docx)) is True
