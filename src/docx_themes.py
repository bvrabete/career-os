"""Theme configuration presets for pure-Python DOCX CV generation."""

from typing import Any

from docx.shared import Inches, Pt, RGBColor


def resolve_docx_theme(template: str | None) -> dict[str, Any]:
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
