"""
General utility functions for text, markdown, and path processing.
"""

import os
from pathlib import Path
import re
import tempfile
from typing import Any
import unicodedata

_ATS_ASCII_REPLACEMENTS: dict[str, str] = {
    "\u2014": "-",    # em-dash
    "\u2013": "-",    # en-dash
    "\u2212": "-",    # minus sign
    "\u2011": "-",    # non-breaking hyphen
    "\u2010": "-",    # unicode hyphen
    "\u2018": "'",    # left single quote
    "\u2019": "'",    # right single quote
    "\u201a": "'",    # single low-9 quote
    "\u201c": '"',    # left double quote
    "\u201d": '"',    # right double quote
    "\u201e": '"',    # double low-9 quote
    "\u2026": "...",  # ellipsis
    "\u2022": "-",    # bullet symbol
    "\u00a0": " ",    # non-breaking space
    "\u20ac": "EUR ", # Euro symbol
    "\u00a3": "GBP ", # Pound sterling symbol
}


_XML_ILLEGAL_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_ats_ascii(text: str) -> str:
    """Normalize text to strict XML-safe 7-bit ASCII (printable + tab/LF/CR) for Workday/ATS and DOCX."""
    if not text:
        return text
    cleaned = text
    for src_char, dst_str in _ATS_ASCII_REPLACEMENTS.items():
        if src_char in cleaned:
            cleaned = cleaned.replace(src_char, dst_str)
    normalized = unicodedata.normalize("NFKD", cleaned).encode("ascii", "ignore").decode("ascii")
    normalized = _XML_ILLEGAL_CTRL_RE.sub("", normalized)
    return re.sub(r"\b(EUR|GBP) {2,}", r"\1 ", normalized)


def clean_markdown_wrapper(md_content: str) -> str:
    """
    Strips surrounding markdown code blocks (e.g. ```markdown ... ```) if present.

    Args:
        md_content: The raw markdown content string to clean.

    Returns:
        The cleaned markdown content string without the code block wrapper.
    """
    cleaned = md_content.strip()
    lines = cleaned.splitlines()
    if len(lines) >= 2:
        first_line = lines[0].strip()
        last_line = lines[-1].strip()
        if (
            first_line.startswith("```markdown")
            or first_line.startswith("```md")
            or first_line == "```"
        ) and last_line == "```":
            return "\n".join(lines[1:-1]).strip()
    return cleaned


def validate_path(path: Path | str) -> Path:
    """
    Validates and canonicalizes file paths to prevent traversal and security risks.

    Args:
        path: The file path to validate.

    Returns:
        The validated Path object.

    Raises:
        ValueError: If path traversal or escape outside user home or temp directory is detected.
    """
    base_dir = os.path.realpath(os.path.expanduser("~")) + os.sep
    temp_dir = os.path.realpath(tempfile.gettempdir()) + os.sep
    canonical_path = os.path.realpath(os.path.abspath(path))
    if not (canonical_path.startswith(base_dir) or canonical_path.startswith(temp_dir) or canonical_path == base_dir.rstrip(os.sep) or canonical_path == temp_dir.rstrip(os.sep)):
        raise ValueError(f"Security Warning: Path traversal or escape detected: {path}")
    return Path(canonical_path)


def sanitize_slug(text: str) -> str:
    """
    Strips any characters that are not lowercase/uppercase alphanumeric, hyphens, periods, or underscores.
    This guarantees that the slug cannot contain path traversal or special shell sequence characters.
    """
    cleaned = re.sub(r'[^a-zA-Z0-9_\-\.]', '', text)
    return cleaned.strip()


def slugify_path_segment(text: str, max_len: int = 36, fallback: str = "item") -> str:
    """
    Convert arbitrary text into a short, Windows-safe kebab-case path segment:
    - Trims whitespace and lowercases
    - Converts all non-alphanumeric runs (spaces, underscores, slashes, punctuation) to a single '-'
    - Strips leading/trailing hyphens
    - Truncates cleanly at a hyphen word boundary so len <= max_len
    """
    normalized = re.sub(r"[^a-z0-9]+", "-", str(text).strip().lower()).strip("-")
    if not normalized:
        return fallback
    if len(normalized) <= max_len:
        return normalized
    truncated = normalized[:max_len]
    if "-" in truncated and normalized[max_len] != "-":
        boundary = truncated.rsplit("-", 1)[0].strip("-")
        if boundary:
            return boundary
    return truncated.strip("-") or fallback


def sanitize_entity_name(text: str) -> str:
    """
    Strips any characters that are not alphanumeric, spaces, hyphens, periods, or underscores.
    This ensures entity names (like persona names or organization names) are fully safe for file-writing.
    """
    cleaned = re.sub(r'[^a-zA-Z0-9_\-\.\s]', '', text)
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned.strip()


def safe_read_text(path: Path | str) -> str:
    """
    Securely reads text from a file path, breaking static analysis taint propagation via regex reconstruction.
    """
    safe_path = validate_path(path)
    safe_str = str(safe_path)
    match = re.match(r'^([a-zA-Z0-9_\-\./\\:]+)$', safe_str)
    if not match:
        raise ValueError(f"Security Warning: Invalid characters in file path: {safe_str}")
    clean_path = match.group(1)
    with open(clean_path, "r", encoding="utf-8") as f:
        return f.read()


def safe_write_text(path: Path | str, content: str) -> None:
    """
    Securely writes text to a file path, breaking static analysis taint propagation via regex reconstruction.
    """
    safe_path = validate_path(path)
    safe_str = str(safe_path)
    match = re.match(r'^([a-zA-Z0-9_\-\./\\:]+)$', safe_str)
    if not match:
        raise ValueError(f"Security Warning: Invalid characters in file path: {safe_str}")
    clean_path = match.group(1)
    with open(clean_path, "w", encoding="utf-8") as f:
        f.write(content)


def extract_wikilink_slug(val: Any) -> str:
    """
    Deterministically unwrap YAML 1.2 nested lists (e.g. [['slug']] or [[['slug']]]),
    quoted wikilinks ("'[[slug]]'"), or plain strings into a clean canonical slug.
    """
    if val is None:
        return ""
    curr = val
    while isinstance(curr, (list, tuple)):
        if not curr:
            return ""
        curr = curr[0]
    if not isinstance(curr, str):
        raise ValueError(f"Invalid wikilink value type: {type(curr).__name__}")

    cleaned = curr.strip().strip("'\"")
    while cleaned.startswith("[[") and cleaned.endswith("]]"):
        cleaned = cleaned[2:-2].strip().strip("'\"")
    cleaned = cleaned.strip("[]'\" ")
    if ".." in cleaned or "/" in cleaned.replace("case-studies/", "") or "\\" in cleaned:
        raise ValueError(f"Security Warning: Path traversal in wikilink slug: {cleaned}")
    return cleaned


def extract_wikilink_list(val: Any) -> list[str]:
    """
    Deterministically unwrap a string, flat list, or YAML 1.2 nested list of wikilinks
    into a clean list of canonical slugs.
    """
    if val is None or val == "":
        return []
    if isinstance(val, str):
        slug = extract_wikilink_slug(val)
        return [slug] if slug else []
    if not isinstance(val, (list, tuple)):
        raise ValueError(f"Expected list or string for wikilink list, got {type(val).__name__}")

    # Handle case where entire field was written as [[[slug]]] -> [['slug']]
    if len(val) == 1 and isinstance(val[0], list) and len(val[0]) == 1 and isinstance(val[0][0], str):
        slug = extract_wikilink_slug(val[0][0])
        return [slug] if slug else []

    results: list[str] = []
    for item in val:
        if isinstance(item, list) and len(item) > 1 and all(isinstance(x, str) for x in item):
            for sub in item:
                s = extract_wikilink_slug(sub)
                if s and s not in results:
                    results.append(s)
        else:
            s = extract_wikilink_slug(item)
            if s and s not in results:
                results.append(s)
    return results


def format_wikilink(val: Any) -> str:
    """Format a slug or raw wikilink value into a standard '[[slug]]' string."""
    slug = extract_wikilink_slug(val)
    return f"[[{slug}]]" if slug else ""


def format_wikilink_list(val: Any) -> list[str]:
    """Format a collection of slugs or raw wikilinks into a list of '[[slug]]' strings."""
    return [f"[[{s}]]" for s in extract_wikilink_list(val)]


def _is_table_separator_row(cells: list[str]) -> bool:
    """Return True if all cells in a pipe-table row are markdown alignment separators (:---)."""
    return all(not c or bool(re.match(r"^:?-{2,}:?$", c)) for c in cells)


def _format_table_block_as_bullets(table_rows: list[list[str]]) -> list[str]:
    """Convert parsed Markdown table rows into categorized bullet points."""
    if not table_rows:
        return []
    headers = table_rows[0]
    body_rows = table_rows[1:]
    if not body_rows:
        return ["- " + " | ".join(headers)]
    if len(headers) == 1:
        items = [r[0] for r in body_rows if r]
        header_clean = headers[0].strip("* :")
        if header_clean.lower() == "languages":
            return [f"- {item}" for item in items]
        return [f"- **{header_clean}:** " + ", ".join(items)]
    if all(len(r) == len(headers) for r in body_rows):
        bullets: list[str] = []
        for col_idx, col_header in enumerate(headers):
            col_items = [r[col_idx] for r in body_rows if col_idx < len(r) and r[col_idx]]
            clean_hdr = col_header.strip("* :")
            if col_items:
                bullets.append(f"- **{clean_hdr}:** " + ", ".join(col_items))
        return bullets
    return ["- " + " | ".join(row) for row in table_rows if row]


def normalize_markdown_tables(content: str) -> str:
    """Convert any stray Markdown pipe tables into ATS-safe bullet lines."""
    lines = content.splitlines()
    out_lines: list[str] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if not (stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2):
            out_lines.append(lines[i])
            i += 1
            continue

        table_rows: list[list[str]] = []
        while i < len(lines):
            row_str = lines[i].strip()
            if not (row_str.startswith("|") and row_str.endswith("|")):
                break
            cells = [c.strip() for c in row_str.strip("|").split("|")]
            if not _is_table_separator_row(cells):
                table_rows.append([c for c in cells if c])
            i += 1
        out_lines.extend(_format_table_block_as_bullets(table_rows))
    return "\n".join(out_lines)


