"""Regression tests for CV quality gates, auditor calibration, bullet caps, and evidence hygiene."""

from pathlib import Path

import pytest

from generation.cv_renderer import (
    compress_structured_cv_deterministically,
    parse_and_render_structured_cv,
    validate_no_cv_placeholders,
)
from generation.evidence_mapping import parse_experience_entry_to_dict
from generation.formatting import _extract_compressed_summary
from generation.retrieval import retrieve_and_score_projects
from schemas.cv_models import ContactHeader, CVRoleEntry, StructuredCVDocument

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_auditor_prompt_has_no_hardcoded_rubber_stamp_scores() -> None:
    """Ensure auditor.txt never hardcodes example scores like 45/27/18/90 or '\"pass\": true'."""
    auditor_prompt = (REPO_ROOT / "src" / "prompts" / "cv_gen" / "auditor.txt").read_text(encoding="utf-8")
    assert '"score": 45' not in auditor_prompt
    assert '"score": 27' not in auditor_prompt
    assert '"score": 18' not in auditor_prompt
    assert '"total_score": 90' not in auditor_prompt
    assert '"pass": true,' not in auditor_prompt
    assert "CAREER-STREAM CALIBRATION" in auditor_prompt


def test_drafter_prompt_enforces_career_stream_and_role_bullet_caps() -> None:
    """Ensure drafter_system.txt includes canonical career-stream framing and hard per-role bullet caps."""
    drafter_prompt = (REPO_ROOT / "src" / "prompts" / "cv_gen" / "drafter_system.txt").read_text(encoding="utf-8")
    assert "HARD PER-ROLE BULLET CAPS" in drafter_prompt
    assert "professional_ic" in drafter_prompt
    assert "people_management" in drafter_prompt
    assert "executive" in drafter_prompt
    assert "operations_support" in drafter_prompt


@pytest.mark.parametrize(
    "bad_text",
    [
        "# [Your Full Name]\nEmail: test@domain.com",
        "# Jane Doe\nEmail: your.email@example.com",
        "# Jane Doe\nPhone: +1 555-1234",
        "# Jane Doe\n*University of [Your University]*",
        "# Jane Doe\nFeel free to customize the details as needed.",
    ],
)
def test_placeholder_gate_rejects_template_and_chatbot_leaks(bad_text: str) -> None:
    """Fail fast whenever template placeholders or chatbot commentary leak into generated CV output."""
    with pytest.raises(ValueError, match="forbidden template placeholder"):
        validate_no_cv_placeholders(bad_text)

    with pytest.raises(ValueError, match="forbidden template placeholder"):
        parse_and_render_structured_cv(bad_text)


@pytest.mark.parametrize(
    ("max_pages", "expected_role1", "expected_role2", "expected_earlier"),
    [
        (1, 4, 3, 1),
        (2, 5, 4, 1),
        (3, 6, 4, 2),
    ],
)
def test_deterministic_per_role_bullet_caps(
    max_pages: int, expected_role1: int, expected_role2: int, expected_earlier: int
) -> None:
    """Verify deterministic bullet caps prevent 14-15 bullet single-role dumps across all page budgets."""
    cv = StructuredCVDocument(
        contact=ContactHeader(full_name="Jane Doe", email="jane@example.org"),
        professional_summary="Summary.",
        experience_roles=[
            CVRoleEntry(
                title="Principal Engineer",
                organization="Acme",
                dates_display="2024 - Present",
                bullets=[f"Achievement {i}" for i in range(15)],
            ),
            CVRoleEntry(
                title="Staff Engineer",
                organization="Beta",
                dates_display="2020 - 2024",
                bullets=[f"Achievement {i}" for i in range(10)],
            ),
        ],
        earlier_career_roles=[
            CVRoleEntry(
                title="Software Engineer",
                organization="Gamma",
                dates_display="2010 - 2015",
                bullets=[f"Early achievement {i}" for i in range(5)],
            ),
        ],
    )
    compressed = compress_structured_cv_deterministically(cv, max_pages=max_pages)
    assert len(compressed.experience_roles[0].bullets) == expected_role1
    assert len(compressed.experience_roles[1].bullets) == expected_role2
    assert len(compressed.earlier_career_roles[0].bullets) == expected_earlier


def test_parse_experience_entry_strips_case_study_links_and_keeps_metadata() -> None:
    """Case-study index links must never be extracted as achievement bullets; metadata must be preserved."""
    raw_entry = """--- CAREER ENTRY: acme-principal.md | SEMANTIC RELEVANCE SCORE: 88 ---
---
title: Principal Engineer
organization: "[[acme-corp]]"
location: Amsterdam, Netherlands
dates:
  start: "2024-04"
  end: "Present"
---
## Achievements
- Reduced p99 API latency by 45% across 12 Go microservices.

## Key Case Studies Referenced
- [[case-studies/acme-queue-processor]] — Containerized background worker for event replay.
- case-studies/acme-gateway — Zero-trust API gateway rollout.
--- END CAREER ENTRY ---
"""
    parsed = parse_experience_entry_to_dict(raw_entry)
    assert parsed["organization"] == "Acme Corp"
    assert parsed["location"] == "Amsterdam, Netherlands"
    assert parsed["dates_display"] == "2024-04 - Present"
    assert len(parsed["achievements"]) == 1
    assert "p99 API latency" in parsed["achievements"][0]
    assert not any("case-studies/" in b for b in parsed["achievements"])


def test_extract_compressed_summary_cleans_json_array_and_broken_bold_prefix() -> None:
    """Verify _extract_compressed_summary unwraps list JSON and strips malformed 'Role**:' prefixes."""
    raw_json_list = '{\n "summary": [\n "- Built Linux network bonding stack in C."\n ]\n}'
    assert _extract_compressed_summary(raw_json_list) == "Built Linux network bonding stack in C."

    broken_bold = "Senior Software Solutions Engineer**: Led InfiniBand and RDMA kernel integration."
    assert _extract_compressed_summary(broken_bold) == "Led InfiniBand and RDMA kernel integration."


def test_retrieve_and_score_projects_respects_cv_exclude_frontmatter(tmp_path: Path) -> None:
    """Projects marked with 'cv_exclude: true' in YAML frontmatter must be excluded from CV retrieval."""
    projects_dir = tmp_path / "wiki" / "projects"
    projects_dir.mkdir(parents=True)

    (projects_dir / "hidden-tool.md").write_text(
        "---\ntitle: Internal Resume Bot\ncv_exclude: true\nproject_nature: open_source\n---\n"
        "Automated Python LangGraph resume generator.\n",
        encoding="utf-8",
    )
    (projects_dir / "visible-project.md").write_text(
        "---\ntitle: Distributed Cache\nproject_nature: open_source\n---\n"
        "High-throughput Python distributed cache.\n",
        encoding="utf-8",
    )

    results = retrieve_and_score_projects(tmp_path, keywords=["Python", "LangGraph"], retrieved_exp_slugs=[])
    combined = "\n".join(results)
    assert "visible-project.md" in combined
    assert "hidden-tool.md" not in combined
