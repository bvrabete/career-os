"""
Module for generating high-quality PDFs from Markdown content
using WeasyPrint and customizable CSS templates.
"""

import contextlib
import io
import logging
import os
from pathlib import Path
from typing import Any

from docx_generator import normalize_markdown_tables
from kb_config import get_wiki_dir
import markdown2
from utils import clean_markdown_wrapper as _clean_markdown_wrapper, sanitize_ats_ascii
import yaml

try:
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from weasyprint import CSS, HTML
    HAS_WEASYPRINT = True
except (ImportError, OSError):
    HAS_WEASYPRINT = False
    CSS = None  # type: ignore[assignment, misc]
    HTML = None  # type: ignore[assignment, misc]

logger = logging.getLogger(__name__)


def _resolve_css_path(css_template_path: str) -> Path | None:
    """
    Resolves the CSS template path by checking several potential locations,
    prioritizing the external wiki directory, and falling back to the repository.
    Supports theme names (e.g. 'executive', 'compact', 'base') as well as file paths.
    """
    css_path = Path(css_template_path)
    if css_path.exists():
        return css_path

    css_filename = css_template_path if css_template_path.endswith(".css") else f"{css_template_path}.css"

    # Try to resolve relative to the external wiki directory with higher priority
    try:
        wiki_dir = get_wiki_dir()
        paths_to_try = [
            wiki_dir / css_template_path,
            wiki_dir / css_filename,
            wiki_dir / "templates" / css_template_path,
            wiki_dir / "templates" / css_filename,
            wiki_dir / "templates" / Path(css_filename).name,
        ]
        for p in paths_to_try:
            if p.exists():
                return p
    except Exception as e:
        logger.debug(f"Could not resolve via external wiki_dir: {e}")

    # Fallback to repository template locations if still not found
    repo_root = Path(__file__).resolve().parent.parent
    candidate_locations = [
        repo_root / "llm-wiki.template" / "templates" / Path(css_filename).name,
        repo_root / "llm-wiki" / "templates" / Path(css_filename).name,
        repo_root / "templates" / Path(css_filename).name,
        repo_root / css_template_path,
        repo_root / css_filename,
    ]
    for loc in candidate_locations:
        if loc.exists():
            return loc

    return None


def _extract_frontmatter(content: str) -> tuple[str, dict[str, Any]]:
    """
    Extracts and returns (remaining_content, frontmatter_dict).
    Supports multiple frontmatters sequentially without regex.
    """
    remaining = content.strip()
    combined_metadata: dict[str, Any] = {}

    while remaining.startswith("---"):
        lines = remaining.splitlines()
        if len(lines) < 2:
            break

        # Find the index of the line that closes this frontmatter block
        closing_idx = -1
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                closing_idx = idx
                break

        if closing_idx == -1:
            break

        yaml_content = "\n".join(lines[1:closing_idx])
        try:
            metadata = yaml.safe_load(yaml_content)
            if isinstance(metadata, dict):
                combined_metadata.update(metadata)
        except Exception as e:
            logger.warning(f"Failed to parse YAML frontmatter: {e}")

        # The remaining content starts after the closing "---" line
        remaining = "\n".join(lines[closing_idx + 1:]).strip()

    return remaining, combined_metadata


def _build_header_html(metadata: dict[str, Any]) -> str:
    """
    Constructs a styled HTML header from metadata if personal details are present.
    """
    if not metadata or "name" not in metadata:
        return ""

    name = metadata["name"]
    contact_keys = [
        "position", "position_title", "role", "email", "phone",
        "location", "linkedin", "github", "website", "web"
    ]
    contact_parts = []

    for key in contact_keys:
        value = metadata.get(key)
        if value:
            contact_parts.append(str(value))

    contact_line = " &nbsp;|&nbsp; ".join(contact_parts)
    return f"<h1>{name}</h1>\n<p>{contact_line}</p>\n"


def generate_pdf(md_content: str, output_path: str, css_template_path: str | None = None) -> bool:
    """
    Converts Markdown content to a PDF using WeasyPrint and an optional CSS template.

    Args:
        md_content: Markdown source string.
        output_path: Path where the resulting PDF will be saved.
        css_template_path: Optional path to a CSS template file for custom styling.

    Returns:
        bool: True if generation was successful, False otherwise.
    """
    logger.info(f"Generating PDF for {output_path}...")

    if HTML is None:
        logger.error(
            "WeasyPrint or its system dependencies (GTK/Pango) are not installed. Cannot generate PDF."
        )
        return False

    # Clean leading/trailing markdown code blocks if the entire content is wrapped
    cleaned_md = _clean_markdown_wrapper(md_content)

    # Extract and parse YAML frontmatter
    body_md, metadata = _extract_frontmatter(cleaned_md)
    body_md = sanitize_ats_ascii(normalize_markdown_tables(body_md))

    # 1. Convert Markdown to HTML
    # Use extras for common MD features (tables, code blocks, cuddled lists, snake_case safety)
    html_body: str = markdown2.markdown(
        body_md, extras=["fenced-code-blocks", "tables", "header-ids", "cuddled-lists", "code-friendly"]
    )

    # Build header HTML from frontmatter
    header_html = _build_header_html(metadata)

    # 2. Wrap in basic HTML structure
    full_html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Curriculum Vitae</title>
    </head>
    <body>
        <div class="cv-container">
            {header_html}{html_body}
        </div>
    </body>
    </html>
    """

    # 3. Prepare CSS
    stylesheets: list[CSS] = []
    if css_template_path:
        css_path = _resolve_css_path(css_template_path)
        if css_path:
            stylesheets.append(CSS(filename=str(css_path)))
            logger.info(f"Using CSS template: {css_path}")
        else:
            logger.warning(
                f"CSS template not found at {css_template_path}, using default styling.")

    # 4. Generate PDF
    try:
        HTML(string=full_html, base_url=os.getcwd()).write_pdf(
            output_path, stylesheets=stylesheets)
        logger.info(f"Successfully saved PDF to {output_path}")
        return True
    except Exception as e:
        logger.exception(f"Failed to generate PDF: {str(e)}")
        return False


if __name__ == "__main__":
    # Test run
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    test_md = "# Test CV\n\nThis is a test PDF generation.\n\n- Point 1\n- Point 2"
    generate_pdf(test_md, "test_cv.pdf", "templates/base.css")
