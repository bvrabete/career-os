"""Job description normalization into frontmattered Markdown and distilled-body extraction."""

import re
from typing import Any

import yaml

RAW_JD_HEADING = "## Raw Job Description"


def extract_distilled_jd_body(text: str) -> str:
    """Return distilled JD sections if frontmattered Markdown is provided, else return raw text."""
    fm_match = re.match(r"^---\n.*?\n---\s*\n?", text, re.DOTALL)
    if not fm_match:
        return text
    body = text[fm_match.end() :]
    raw_idx = body.find(RAW_JD_HEADING)
    if raw_idx != -1:
        body = body[:raw_idx]
    return body.strip()


def _format_requirement_lines(requirements: list[dict[str, Any]], essential: bool) -> list[str]:
    """Format requirement bullets filtered by essential vs. non-essential priority."""
    lines: list[str] = []
    for req in requirements:
        if not isinstance(req, dict):
            continue
        is_essential = str(req.get("priority") or "").lower() == "essential"
        if is_essential != essential:
            continue
        text = str(req.get("text") or "").strip()
        if text:
            lines.append(f"- {text}")
    return lines


def build_normalized_jd_markdown(
    raw_jd: str,
    state: dict[str, Any],
    source_file: str = "",
) -> str:
    """Build frontmattered Markdown for a job description from analyzed pipeline state."""
    frontmatter: dict[str, Any] = {
        "type": "job-description",
        "title": str(state.get("target_role") or ""),
        "company": str(state.get("target_employer_name") or ""),
        "organization_slug": str(state.get("target_organization_slug") or ""),
        "locations": [str(loc) for loc in state.get("target_locations", []) if loc],
        "work_mode": str(state.get("work_mode") or "unspecified"),
        "employment_contract": str(state.get("employment_contract") or "unspecified"),
        "host_country": state.get("host_country"),
        "career_stream": str(state.get("career_stream") or ""),
        "career_level": str(state.get("career_level") or ""),
        "suggested_region": str(state.get("target_region") or ""),
        "suggested_track": str(state.get("target_track") or ""),
        "keywords": [str(kw) for kw in state.get("primary_keywords", []) if kw],
        "source_file": source_file,
    }
    fm_yaml = yaml.safe_dump(frontmatter, sort_keys=False, allow_unicode=True).strip()

    reqs = [r for r in state.get("requirements", []) if isinstance(r, dict)]
    essential_lines = _format_requirement_lines(reqs, essential=True)
    preferred_lines = _format_requirement_lines(reqs, essential=False)
    persona = str(state.get("target_persona") or "").strip()

    sections = [
        f"---\n{fm_yaml}\n---",
        f"## Role Overview\n\n{persona or 'N/A'}",
        "## Required Qualifications (Essential)\n\n" + ("\n".join(essential_lines) if essential_lines else "- None extracted"),
        "## Preferred Qualifications (Important / Supporting)\n\n"
        + ("\n".join(preferred_lines) if preferred_lines else "- None extracted"),
        f"{RAW_JD_HEADING}\n\n{raw_jd.strip()}",
    ]
    return "\n\n".join(sections) + "\n"
