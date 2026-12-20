"""
Module for generating Word Documents (.docx) from Markdown content.
Uses pure-Python markdown-it-py (CommonMark AST) and python-docx to ensure
100% OS-independence, semantic Word Heading 1-4 hierarchy, and Workday/ATS safety.
"""

import logging
from pathlib import Path
from typing import Any

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from markdown_it import MarkdownIt
from markdown_it.token import Token

from utils import (
    clean_markdown_wrapper as _clean_markdown_wrapper,
    normalize_markdown_tables,
    sanitize_ats_ascii,
)

logger = logging.getLogger(__name__)
_MD_PARSER = MarkdownIt("commonmark")


def _strip_yaml_frontmatter(content: str) -> str:
    """Strip leading YAML frontmatter blocks (--- ... ---) from markdown content before DOCX rendering."""
    remaining = content.strip()
    while remaining.startswith("---"):
        lines = remaining.splitlines()
        if len(lines) < 2:
            break
        closing_idx = -1
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                closing_idx = idx
                break
        if closing_idx == -1:
            break
        candidate_fm = "\n".join(lines[1:closing_idx])
        if ":" not in candidate_fm:
            break
        remaining = "\n".join(lines[closing_idx + 1:]).strip()
    return remaining


def add_hyperlink(
    paragraph: Any,
    url: str,
    text: str,
    bold: bool = False,
    italic: bool = False,
    font_size: Any | None = None,
    font_family: str = "Arial",
) -> Any:
    """Add an XML hyperlink (clickable link) to a paragraph using python-docx relationships."""
    part = paragraph.part
    r_id = part.relate_to(url, RT.HYPERLINK, is_external=True)

    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    new_run = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")

    r_fonts = OxmlElement("w:rFonts")
    r_fonts.set(qn("w:ascii"), font_family)
    r_fonts.set(qn("w:hAnsi"), font_family)
    r_pr.append(r_fonts)

    if font_size is not None:
        sz_val = str(int(round(font_size.pt * 2)))
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), sz_val)
        r_pr.append(sz)

    if bold:
        r_pr.append(OxmlElement("w:b"))
    if italic:
        r_pr.append(OxmlElement("w:i"))

    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0056B3")
    r_pr.append(color)

    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    r_pr.append(u)

    new_run.append(r_pr)

    text_node = OxmlElement("w:t")
    text_node.set(qn("xml:space"), "preserve")
    text_node.text = text
    new_run.append(text_node)

    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)
    return hyperlink


def _append_styled_run(
    paragraph: Any,
    text: str,
    bold: bool = False,
    italic: bool = False,
    code_color: RGBColor | None = None,
) -> None:
    """Append a single styled run to a paragraph."""
    run = paragraph.add_run(text)
    if bold:
        run.bold = True
    if italic:
        run.italic = True
    if code_color is not None:
        run.font.color.rgb = code_color


def _render_inline_children(
    paragraph: Any,
    children: list[Token],
    code_color: RGBColor | None = None,
    link_font_size: Any | None = None,
    font_family: str = "Arial",
) -> None:
    """Walk markdown-it inline tokens and append formatted runs and XML hyperlinks."""
    bold_depth = 0
    italic_depth = 0
    active_link_url: str | None = None

    for child in children:
        t_type = child.type
        if t_type == "strong_open":
            bold_depth += 1
        elif t_type == "strong_close":
            bold_depth = max(0, bold_depth - 1)
        elif t_type == "em_open":
            italic_depth += 1
        elif t_type == "em_close":
            italic_depth = max(0, italic_depth - 1)
        elif t_type == "link_open":
            href = child.attrGet("href")
            active_link_url = str(href) if href else None
        elif t_type == "link_close":
            active_link_url = None
        elif t_type == "text":
            if not child.content:
                continue
            if active_link_url:
                add_hyperlink(
                    paragraph,
                    active_link_url,
                    child.content,
                    bold=bold_depth > 0,
                    italic=italic_depth > 0,
                    font_size=link_font_size,
                    font_family=font_family,
                )
            else:
                _append_styled_run(paragraph, child.content, bold=bold_depth > 0, italic=italic_depth > 0)
        elif t_type == "code_inline":
            _append_styled_run(paragraph, child.content, bold=True, italic=italic_depth > 0, code_color=code_color)
        elif t_type == "softbreak":
            paragraph.add_run(" ")
        elif t_type == "hardbreak":
            paragraph.add_run().add_break()


def add_formatted_runs(
    paragraph: Any,
    text: str,
    code_color: RGBColor | None = None,
    link_font_size: Any | None = None,
    font_family: str = "Arial",
) -> None:
    """Parse inline Markdown (bold, italic, code, links) via CommonMark AST and append to paragraph."""
    tokens = _MD_PARSER.parseInline(text, {})
    if tokens and tokens[0].children:
        _render_inline_children(
            paragraph,
            tokens[0].children,
            code_color=code_color,
            link_font_size=link_font_size,
            font_family=font_family,
        )
    elif text:
        paragraph.add_run(text)


def _style_paragraph_runs(
    paragraph: Any,
    font_size: Any,
    default_color: RGBColor,
    force_color: bool = False,
    font_family: str = "Arial",
) -> None:
    """Apply consistent font family, size, and color to all runs in a paragraph."""
    for run in paragraph.runs:
        run.font.name = font_family
        run.font.size = font_size
        if force_color or not run.font.color.rgb:
            run.font.color.rgb = default_color


def _add_heading_run(
    doc: Any,
    level: int,
    text: str,
    color_primary: RGBColor,
    font_size: Any,
    font_family: str,
    space_before: Any,
    space_after: Any,
    center: bool = False,
    left_indent: Any | None = None,
) -> None:
    """Create a semantic Word Heading paragraph and append a formatted non-italic bold run."""
    p = doc.add_heading(level=level)
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = space_before
    p.paragraph_format.space_after = space_after
    if left_indent is not None:
        p.paragraph_format.left_indent = left_indent

    run = p.add_run(text)
    run.bold = True
    run.italic = False
    run.font.name = font_family
    run.font.size = font_size
    run.font.color.rgb = color_primary


def _add_title_header(
    doc: Any, text: str, color_primary: RGBColor, title_size: Any = Pt(22), font_family: str = "Arial"
) -> None:
    """Format and add the main candidate name as semantic Word Heading 1."""
    _add_heading_run(doc, 1, text, color_primary, title_size, font_family, Pt(0), Pt(4), center=True)


def _add_section_header(
    doc: Any, text: str, color_primary: RGBColor, heading_size: Any = Pt(13), font_family: str = "Arial"
) -> None:
    """Format and add a top-level CV section header as semantic Word Heading 2."""
    _add_heading_run(doc, 2, text, color_primary, heading_size, font_family, Pt(12), Pt(4), left_indent=Inches(0))


def _add_subsection_header(
    doc: Any, text: str, color_primary: RGBColor, font_family: str = "Arial"
) -> None:
    """Format and add a role title header as semantic Word Heading 3 (bold, non-italic for Workday ATS)."""
    _add_heading_run(doc, 3, text, color_primary, Pt(11.5), font_family, Pt(9), Pt(2))


def _add_role_header(
    doc: Any, text: str, color_primary: RGBColor, font_family: str = "Arial"
) -> None:
    """Format and add a level-4 sub-header as semantic Word Heading 4."""
    _add_heading_run(doc, 4, text, color_primary, Pt(10.5), font_family, Pt(8), Pt(2))


def _add_horizontal_rule(doc: Any) -> None:
    """Add a clean Word XML paragraph bottom border (zero literal underscore characters for ATS safety)."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = Pt(1)

    p_pr = p._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "D0D5DD")
    p_bdr.append(bottom)
    p_pr.append(p_bdr)


def _add_bullet_item(
    doc: Any,
    text: str,
    color_text: RGBColor,
    body_size: Any = Pt(10.5),
    space_after: Any = Pt(3),
    style_name: str = "List Bullet",
    code_color: RGBColor | None = None,
    font_family: str = "Arial",
) -> None:
    """Format and add a bullet or numbered list item to the document."""
    p = doc.add_paragraph(style=style_name)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = space_after
    p.paragraph_format.line_spacing = 1.2

    add_formatted_runs(p, text, code_color=code_color, link_font_size=body_size, font_family=font_family)
    _style_paragraph_runs(p, body_size, color_text, font_family=font_family)


def _add_standard_paragraph(
    doc: Any,
    line: str,
    idx: int,
    color_secondary: RGBColor,
    color_text: RGBColor,
    body_size: Any = Pt(10.5),
    is_contact_override: bool | None = None,
    code_color: RGBColor | None = None,
    font_family: str = "Arial",
) -> None:
    """Format and add a standard body paragraph or centered contact info line."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.2

    if is_contact_override is not None:
        is_contact_line = is_contact_override
    else:
        is_contact_line = idx < 8 and (
            any(kw in line.lower() for kw in ["@ ", "phone", "linkedin", "address", "email", "github"])
            or "|" in line
            or "  " in line
        )

    if is_contact_line:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(8)

    target_size = Pt(9.5) if is_contact_line else body_size
    add_formatted_runs(p, line, code_color=code_color, link_font_size=target_size, font_family=font_family)
    _style_paragraph_runs(
        p,
        target_size,
        color_secondary if is_contact_line else color_text,
        force_color=is_contact_line,
        font_family=font_family,
    )


def _resolve_docx_theme(template: str | None) -> dict[str, Any]:
    """Resolve margins, color tokens, font family, and font sizes for the given DOCX template."""
    name = (template or "base").lower()
    if "compact" in name:
        return {
            "font_family": "Arial",
            "margin": Inches(0.55),
            "primary": RGBColor(26, 54, 93),
            "secondary": RGBColor(74, 85, 104),
            "text": RGBColor(45, 55, 72),
            "body_size": Pt(9.5),
            "title_size": Pt(18),
            "heading_size": Pt(11.5),
            "space_after": Pt(2),
        }
    if "executive" in name:
        return {
            "font_family": "Arial",
            "margin": Inches(0.75),
            "primary": RGBColor(15, 34, 64),
            "secondary": RGBColor(90, 101, 120),
            "text": RGBColor(45, 55, 72),
            "body_size": Pt(10.5),
            "title_size": Pt(22),
            "heading_size": Pt(13),
            "space_after": Pt(3),
        }
    return {
        "font_family": "Arial",
        "margin": Inches(0.75),
        "primary": RGBColor(19, 56, 75),
        "secondary": RGBColor(102, 109, 137),
        "text": RGBColor(40, 40, 40),
        "body_size": Pt(10.0),
        "title_size": Pt(20),
        "heading_size": Pt(12.5),
        "space_after": Pt(2.5),
    }


def _render_heading_token(doc: Any, tag: str, text: str, theme: dict[str, Any]) -> None:
    """Dispatch a CommonMark heading token (h1-h4) to the matching semantic Word Heading style."""
    clean_text = text.strip()
    if not clean_text:
        return
    font_family = theme.get("font_family", "Arial")
    if tag == "h1":
        _add_title_header(doc, clean_text, theme["primary"], title_size=theme["title_size"], font_family=font_family)
    elif tag == "h2":
        _add_section_header(
            doc, clean_text, theme["primary"], heading_size=theme["heading_size"], font_family=font_family
        )
    elif tag == "h3":
        _add_subsection_header(doc, clean_text, theme["primary"], font_family=font_family)
    else:
        _add_role_header(doc, clean_text, theme["primary"], font_family=font_family)


def _render_ast_tokens(doc: Any, tokens: list[Token], theme: dict[str, Any]) -> None:
    """Walk a CommonMark token stream and render semantic Word elements."""
    list_stack: list[str] = []
    after_h1 = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.type == "heading_open" and i + 1 < len(tokens):
            inline_tok = tokens[i + 1]
            _render_heading_token(doc, tok.tag, inline_tok.content, theme)
            after_h1 = tok.tag == "h1"
            i += 3
            continue
        if tok.type == "bullet_list_open":
            list_stack.append("List Bullet")
        elif tok.type == "ordered_list_open":
            list_stack.append("List Number")
        elif tok.type in {"bullet_list_close", "ordered_list_close"}:
            if list_stack:
                list_stack.pop()
        elif tok.type == "hr":
            _add_horizontal_rule(doc)
            after_h1 = False
        elif tok.type == "paragraph_open" and i + 1 < len(tokens):
            inline_tok = tokens[i + 1]
            if list_stack:
                _add_bullet_item(
                    doc,
                    inline_tok.content,
                    theme["text"],
                    body_size=theme["body_size"],
                    space_after=theme["space_after"],
                    style_name=list_stack[-1],
                    code_color=theme["primary"],
                    font_family=theme.get("font_family", "Arial"),
                )
            else:
                _add_standard_paragraph(
                    doc,
                    inline_tok.content,
                    i,
                    theme["secondary"],
                    theme["text"],
                    body_size=theme["body_size"],
                    is_contact_override=after_h1,
                    code_color=theme["primary"],
                    font_family=theme.get("font_family", "Arial"),
                )
            after_h1 = False
            i += 3
            continue
        i += 1


def generate_docx(md_content: str, output_path: str, template: str | None = None) -> bool:
    """
    Convert Markdown content to a Word Document (.docx) using CommonMark AST (markdown-it-py)
    and pure-Python python-docx, ensuring 100% OS-independence and Workday/ATS compliance.
    Supports selectable themes ('base', 'executive', 'compact').
    """
    logger.info(f"Generating pure-Python DOCX for {output_path} (theme: {template or 'base'})...")
    try:
        doc = docx.Document()
        theme = _resolve_docx_theme(template)

        for section in doc.sections:
            section.top_margin = theme["margin"]
            section.bottom_margin = theme["margin"]
            section.left_margin = theme["margin"]
            section.right_margin = theme["margin"]

        cleaned_md = sanitize_ats_ascii(
            normalize_markdown_tables(_strip_yaml_frontmatter(_clean_markdown_wrapper(md_content)))
        )
        tokens = _MD_PARSER.parse(cleaned_md)
        _render_ast_tokens(doc, tokens, theme)

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(str(out_path))
        logger.info(f"Successfully saved pure-Python DOCX to {output_path}")
        return True

    except Exception as e:
        logger.exception(f"Failed to generate DOCX via python-docx: {str(e)}")
        return False
