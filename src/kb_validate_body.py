"""Markdown frontmatter parsing, canonical case-study body checks, and contribution-date helpers for kb-validate."""

import re
from typing import Any

import yaml

from schemas.wiki_input_models import (
    ESTABLISHED_CANDIDATE_ATTRIBUTIONS,
    StrictCaseStudyFrontmatter,
    StrictProjectFrontmatter,
    WikiValidationIssue,
    coerce_frontmatter_date_value,
    compute_markdown_body_sha256,
)
from schemas.wiki_models import DateSpan

STATUS_TAG_RE = re.compile(
    r"\[status:\s*(delivered|in_progress|planned|proposed|unknown)\s*\]",
    re.IGNORECASE,
)
ATTRIBUTION_TAG_RE = re.compile(
    r"\[attribution:\s*(candidate_personal|shared_or_team|partner_or_external|unknown)\s*\]",
    re.IGNORECASE,
)
TENURE_TAG_RE = re.compile(r"\[tenure:\s*([^\]]+?)\s*\]", re.IGNORECASE)
BULLET_START_RE = re.compile(r"^(?:[-*+]\s+|\d+\.\s+)")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def extract_tenure_tag_tokens(text: str) -> list[str] | None:
    """Extract normalized lowercase tokens from a canonical [tenure: ...] tag, or None if absent."""
    match = TENURE_TAG_RE.search(text)
    if not match:
        return None
    tokens = [part.strip().lower() for part in match.group(1).split(",") if part.strip()]
    return tokens or None


def split_markdown_frontmatter(raw_text: str) -> tuple[dict[str, Any] | None, str, str]:
    """Split YAML frontmatter and body; return (dict_or_none, body, error_message)."""
    match = re.match(r"^---\r?\n(.*?)\r?\n---(?:\r?\n|$)", raw_text, re.DOTALL)
    if not match:
        return None, raw_text, "Missing YAML frontmatter block delimited by '---'."
    try:
        parsed = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        return None, raw_text[match.end() :], f"Invalid YAML syntax: {exc}"
    if not isinstance(parsed, dict):
        return None, raw_text[match.end() :], "YAML frontmatter must be a mapping."
    coerced = coerce_frontmatter_date_value(parsed)
    return dict(coerced), raw_text[match.end() :], ""


def _date_bounds(date_str: str) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
    """Return conservative (lower, upper) (Y, M, D) bounds for YYYY / YYYY-MM / YYYY-MM-DD."""
    cleaned = date_str.strip()
    if not cleaned or cleaned.lower() == "present":
        return None
    parts = cleaned.split("-")
    if not parts[0].isdigit():
        return None
    year = int(parts[0])
    if len(parts) == 1:
        return (year, 1, 1), (year, 12, 31)
    month = int(parts[1]) if parts[1].isdigit() else 1
    if len(parts) == 2:
        return (year, month, 1), (year, month, 31)
    day = int(parts[2]) if parts[2].isdigit() else 1
    return (year, month, day), (year, month, day)


def span_within_tenure(span: DateSpan, tenure: DateSpan) -> bool:
    """Return True when span falls within tenure (respecting YYYY/YYYY-MM granularity and Present)."""
    span_start = _date_bounds(span.start)
    tenure_start = _date_bounds(tenure.start)
    if span_start and tenure_start and span_start[1] < tenure_start[0]:
        return False
    tenure_end_raw = tenure.end.strip().lower()
    if not tenure_end_raw or tenure_end_raw == "present":
        return True
    span_end_raw = span.end.strip().lower()
    if span_end_raw == "present":
        return False
    span_end = _date_bounds(span.end)
    tenure_end = _date_bounds(tenure.end)
    if span_end and tenure_end and span_end[0] > tenure_end[1]:
        return False
    return True


def extract_h2_sections(body: str) -> dict[str, str]:
    """Return mapping of lowercase normalized H2 heading text to its body content (ignoring code fences)."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    in_fence = False
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            if current is not None:
                sections[current].append(line)
            continue
        if not in_fence:
            h_match = HEADING_RE.match(line)
            if h_match and len(h_match.group(1)) == 2:
                current = h_match.group(2).strip().lower()
                sections.setdefault(current, [])
                continue
        if current is not None:
            sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def _has_non_heading_content(section_text: str) -> bool:
    """Return True when section_text contains substantive non-heading content."""
    for line in section_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped == "---":
            continue
        if HEADING_RE.match(stripped):
            continue
        return True
    return False


def extract_claim_bearing_blocks(section_text: str) -> list[str]:
    """Extract top-level bullets (with nested sub-bullets) and non-heading prose paragraphs from a section."""
    blocks: list[str] = []
    current_lines: list[str] = []
    current_kind: str = ""
    in_fence = False

    def _flush() -> None:
        nonlocal current_lines, current_kind
        if current_lines:
            blocks.append("\n".join(current_lines).strip())
            current_lines = []
            current_kind = ""

    for line in section_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            if current_lines:
                current_lines.append(line)
            continue
        if in_fence:
            if current_lines:
                current_lines.append(line)
            continue
        if not stripped or stripped == "---" or HEADING_RE.match(stripped):
            _flush()
            continue
        if not line[0].isspace() and BULLET_START_RE.match(line):
            _flush()
            current_kind = "bullet"
            current_lines = [line]
        elif current_kind == "bullet" and line[0].isspace():
            current_lines.append(line)
        else:
            if current_kind == "bullet":
                _flush()
            current_kind = "paragraph"
            current_lines.append(line)
    _flush()
    return blocks


def required_case_study_headings(attribution: str) -> list[str]:
    """Return required canonical H2 headings for a case study based on candidate_attribution."""
    headings = ["Context & System Overview"]
    if attribution in ESTABLISHED_CANDIDATE_ATTRIBUTIONS:
        headings.extend(["Candidate Contributions", "Quantified Impact & Results", "Team, Partner & Limitations"])
    elif attribution == "unknown":
        headings.append("Team, Partner & Limitations")
    return headings


def _validate_mixed_item_tags(
    rel_path: str,
    fm: StrictCaseStudyFrontmatter,
    sections: dict[str, str],
    issues: list[WikiValidationIssue],
) -> None:
    """Enforce mandatory item-level [status: ...] and [attribution: ...] tags on mixed/shared case studies."""
    if fm.delivery_status == "mixed":
        for sec_name in ("Candidate Contributions", "Quantified Impact & Results"):
            sec_text = sections.get(sec_name.lower(), "")
            for idx, block in enumerate(extract_claim_bearing_blocks(sec_text), start=1):
                first_line = block.splitlines()[0]
                if not STATUS_TAG_RE.search(first_line):
                    issues.append(
                        WikiValidationIssue(
                            severity="error",
                            rule_code="MISSING_ITEM_STATUS_TAG",
                            file_path=rel_path,
                            message=(
                                f"Section '## {sec_name}' item #{idx} is missing required "
                                "[status: delivered|in_progress|planned|proposed|unknown] tag "
                                "for delivery_status='mixed'."
                            ),
                        )
                    )
    if fm.candidate_attribution == "shared_contributor":
        sec_text = sections.get("candidate contributions", "")
        for idx, block in enumerate(extract_claim_bearing_blocks(sec_text), start=1):
            first_line = block.splitlines()[0]
            if not ATTRIBUTION_TAG_RE.search(first_line):
                issues.append(
                    WikiValidationIssue(
                        severity="error",
                        rule_code="MISSING_ITEM_ATTRIBUTION_TAG",
                        file_path=rel_path,
                        message=(
                            f"Section '## Candidate Contributions' item #{idx} is missing required "
                            "[attribution: candidate_personal|shared_or_team|partner_or_external|unknown] tag "
                            "for candidate_attribution='shared_contributor'."
                        ),
                    )
                )


def validate_case_study_body_and_card(
    rel_path: str,
    body: str,
    fm: StrictCaseStudyFrontmatter,
    issues: list[WikiValidationIssue],
) -> None:
    """Validate case-study context_card body_sha256, canonical H2 headings, and mixed/shared item tags."""
    if fm.context_card is not None:
        actual_hash = compute_markdown_body_sha256(body)
        if fm.context_card.body_sha256 != actual_hash:
            issues.append(
                WikiValidationIssue(
                    severity="error",
                    rule_code="STALE_CONTEXT_CARD",
                    file_path=rel_path,
                    message=(
                        f"context_card.body_sha256 ({fm.context_card.body_sha256[:12]}...) does not match "
                        f"current body SHA-256 ({actual_hash[:12]}...). Review context_card and refresh hash."
                    ),
                )
            )

    sections = extract_h2_sections(body)
    for heading in required_case_study_headings(fm.candidate_attribution):
        key = heading.lower()
        if key not in sections:
            issues.append(
                WikiValidationIssue(
                    severity="error",
                    rule_code="MISSING_REQUIRED_SECTION",
                    file_path=rel_path,
                    message=f"Missing required canonical section '## {heading}'.",
                )
            )
        elif not _has_non_heading_content(sections[key]):
            issues.append(
                WikiValidationIssue(
                    severity="error",
                    rule_code="EMPTY_REQUIRED_SECTION",
                    file_path=rel_path,
                    message=f"Required canonical section '## {heading}' cannot be empty.",
                )
            )

    _validate_mixed_item_tags(rel_path, fm, sections, issues)


def _iter_body_blocks_with_headings(body: str) -> list[tuple[list[str], str]]:
    """Yield (enclosing_headings, block_text) for every claim-bearing block in a Markdown body."""
    results: list[tuple[list[str], str]] = []
    headings: list[tuple[int, str]] = []
    cur_lines: list[str] = []
    cur_kind = ""
    in_fence = False

    def _flush() -> None:
        nonlocal cur_lines, cur_kind
        if cur_lines:
            results.append(([text for _lvl, text in headings], "\n".join(cur_lines).strip()))
            cur_lines = []
            cur_kind = ""

    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            if cur_lines:
                cur_lines.append(line)
            continue
        if in_fence:
            if cur_lines:
                cur_lines.append(line)
            continue
        h_match = HEADING_RE.match(line)
        if h_match:
            _flush()
            lvl = len(h_match.group(1))
            headings = [(h_lvl, h_txt) for h_lvl, h_txt in headings if h_lvl < lvl]
            headings.append((lvl, f"{'#' * lvl} {h_match.group(2).strip()}"))
            continue
        if not stripped or stripped == "---":
            _flush()
            continue
        if not line[0].isspace() and BULLET_START_RE.match(line):
            _flush()
            cur_kind = "bullet"
            cur_lines = [line]
        elif cur_kind == "bullet" and line[0].isspace():
            cur_lines.append(line)
        else:
            if cur_kind == "bullet":
                _flush()
            cur_kind = "paragraph"
            cur_lines.append(line)
    _flush()
    return results


def validate_multi_tenure_project_body(
    rel_path: str,
    body: str,
    fm: StrictProjectFrontmatter,
    issues: list[WikiValidationIssue],
) -> None:
    """Enforce authoritative [tenure: <slug|shared|unknown>] tags on multi-tenure project blocks."""
    declared = fm.declared_experience_slugs()
    if len(declared) <= 1:
        return
    valid_tokens = {slug.lower() for slug in declared} | {"shared", "unknown"}
    for idx, (headings, block) in enumerate(_iter_body_blocks_with_headings(body), start=1):
        first_line = block.splitlines()[0] if block else ""
        tokens = extract_tenure_tag_tokens(first_line)
        if tokens is None:
            for heading in reversed(headings):
                tokens = extract_tenure_tag_tokens(heading)
                if tokens is not None:
                    break
        if tokens is None:
            issues.append(
                WikiValidationIssue(
                    severity="error",
                    rule_code="MISSING_ITEM_TENURE_TAG",
                    file_path=rel_path,
                    message=(
                        f"Multi-tenure project block #{idx} lacks an authoritative [tenure: <slug|shared|unknown>] "
                        "tag on the item or an enclosing heading."
                    ),
                )
            )
            continue
        invalid = [tok for tok in tokens if tok not in valid_tokens]
        if invalid:
            issues.append(
                WikiValidationIssue(
                    severity="error",
                    rule_code="INVALID_TENURE_TAG",
                    file_path=rel_path,
                    message=(
                        f"Multi-tenure project block #{idx} has unknown tenure tag value(s) {invalid}; "
                        f"allowed: {sorted(valid_tokens)}."
                    ),
                )
            )


_TRADEMARK_SYMBOL_RE = re.compile(r"[®™©]")


def validate_no_trademark_symbols(
    rel_path: str,
    raw_fm: dict[str, Any],
    body: str,
    issues: list[WikiValidationIssue],
) -> None:
    """Reject trademark/copyright symbol noise (®, ™, ©) in canonical wiki frontmatter or body."""
    fm_title = str(raw_fm.get("title") or "")
    if _TRADEMARK_SYMBOL_RE.search(fm_title):
        issues.append(
            WikiValidationIssue(
                severity="error",
                rule_code="TRADEMARK_SYMBOL_IN_WIKI",
                file_path=rel_path,
                message="Frontmatter 'title' contains trademark/copyright symbol (®, ™, or ©); strip it for wiki consistency.",
            )
        )
    for line_no, line in enumerate(body.splitlines(), start=1):
        if _TRADEMARK_SYMBOL_RE.search(line):
            issues.append(
                WikiValidationIssue(
                    severity="error",
                    rule_code="TRADEMARK_SYMBOL_IN_WIKI",
                    file_path=rel_path,
                    message=(
                        f"Body line {line_no} contains trademark/copyright symbol (®, ™, or ©); "
                        "strip it for wiki consistency."
                    ),
                )
            )
            break
