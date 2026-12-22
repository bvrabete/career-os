from pathlib import Path
from unittest.mock import patch
import zipfile

from docx import Document
from docx.shared import RGBColor

from docx_generator import (
    _add_bullet_item,
    _add_horizontal_rule,
    _add_role_header,
    _add_section_header,
    _add_standard_paragraph,
    _add_subsection_header,
    _add_title_header,
    add_formatted_runs,
    add_hyperlink,
    generate_docx,
    normalize_markdown_tables,
)
from generate_document_cli import main as doc_cli_main
from generation.cv_renderer import parse_and_render_structured_cv


class TestDocxGenerator:

    def setup_method(self) -> None:
        self.doc = Document()
        self.color_primary = RGBColor(15, 34, 64)
        self.color_secondary = RGBColor(80, 80, 80)
        self.color_text = RGBColor(30, 30, 30)

    def test_add_hyperlink(self) -> None:
        p = self.doc.add_paragraph()
        add_hyperlink(p, "https://example.com", "Example Link")
        assert len(p.runs) == 0  # Hyperlink run is appended under OxmlElement child nodes
        assert "Example Link" in p._p.xml

    def test_inline_ast_styles(self) -> None:
        p = self.doc.add_paragraph()
        add_formatted_runs(p, "***bold italic***")
        assert p.runs[0].text == "bold italic"
        assert p.runs[0].bold
        assert p.runs[0].italic

        p2 = self.doc.add_paragraph()
        add_formatted_runs(p2, "**bold**")
        assert p2.runs[0].text == "bold"
        assert p2.runs[0].bold

        p3 = self.doc.add_paragraph()
        add_formatted_runs(p3, "*italic*")
        assert p3.runs[0].text == "italic"
        assert p3.runs[0].italic

        p4 = self.doc.add_paragraph()
        add_formatted_runs(p4, "[link](https://test.org)")
        assert "link" in p4._p.xml

        p5 = self.doc.add_paragraph()
        add_formatted_runs(p5, "[broken_link")
        assert p5.runs[0].text == "[broken_link"

        p6 = self.doc.add_paragraph()
        add_formatted_runs(p6, "Use `Kubernetes` and **[Email](mailto:a@b.com)**")
        assert any(r.text == "Kubernetes" and r.bold for r in p6.runs)
        assert "Email" in p6._p.xml
        assert "<w:b/>" in p6._p.xml

    def test_add_formatted_runs(self) -> None:
        p = self.doc.add_paragraph()
        add_formatted_runs(p, "Standard text **bold** and *italic* and [link](https://test.org).")
        assert len(p.runs) >= 4

    def test_add_headers_use_semantic_word_styles(self) -> None:
        _add_title_header(self.doc, "Main Title", self.color_primary)
        _add_section_header(self.doc, "Section Header", self.color_primary)
        _add_subsection_header(self.doc, "Subsection Header", self.color_primary)
        _add_role_header(self.doc, "Role Header", self.color_primary)

        assert self.doc.paragraphs[0].text == "Main Title"
        assert getattr(self.doc.paragraphs[0].style, "name", None) == "Heading 1"
        assert self.doc.paragraphs[1].text == "Section Header"
        assert getattr(self.doc.paragraphs[1].style, "name", None) == "Heading 2"
        assert self.doc.paragraphs[2].text == "Subsection Header"
        assert getattr(self.doc.paragraphs[2].style, "name", None) == "Heading 3"
        assert self.doc.paragraphs[2].runs[0].bold is True
        assert self.doc.paragraphs[2].runs[0].italic is False
        assert self.doc.paragraphs[3].text == "Role Header"
        assert getattr(self.doc.paragraphs[3].style, "name", None) == "Heading 4"

    def test_add_horizontal_rule_uses_xml_border_not_underscores(self) -> None:
        _add_horizontal_rule(self.doc)
        p = self.doc.paragraphs[0]
        assert p.text == ""
        assert "pBdr" in p._p.xml
        assert "_____" not in p.text

    def test_add_bullet_item(self) -> None:
        _add_bullet_item(self.doc, "Bullet text **bold**", self.color_text)
        p = self.doc.paragraphs[0]
        assert getattr(p.style, "name", None) == "List Bullet"

    def test_add_standard_paragraph(self) -> None:
        _add_standard_paragraph(self.doc, "Standard text line", 1, self.color_secondary, self.color_text)
        assert self.doc.paragraphs[0].text == "Standard text line"

    def test_add_standard_paragraph_contact(self) -> None:
        _add_standard_paragraph(
            self.doc, "London, UK | +44 | email@address.com", 2, self.color_secondary, self.color_text
        )
        p = self.doc.paragraphs[0]
        assert p.alignment == 1  # WD_ALIGN_PARAGRAPH.CENTER

    def test_generate_docx_success_with_lists_and_multiline_paragraphs(self, tmp_path: Path) -> None:
        test_md = """# Jane Doe
London, UK | +44 | [jane@example.com](mailto:jane@example.com)

---

## Experience
### Principal Software Engineer
**Acme Corp** | London, UK | Jan 2022 - Present

First line of a soft-wrapped paragraph
continued on a second line.

- Bullets go here **bold**
- Bullet 2 *italic* and [link](https://google.com)

1. Ordered item one
2. Ordered item two

#### Subrole Header
Paragraph here."""

        out_path = tmp_path / "output.docx"
        assert generate_docx(test_md, str(out_path))
        doc = Document(str(out_path))
        styles = [getattr(p.style, "name", None) for p in doc.paragraphs]
        assert "Heading 1" in styles
        assert "Heading 2" in styles
        assert "Heading 3" in styles
        assert "Heading 4" in styles
        assert "List Bullet" in styles
        assert "List Number" in styles
        # Soft-wrapped paragraph merged into a single paragraph
        assert any(
            "First line of a soft-wrapped paragraph continued on a second line." in p.text
            for p in doc.paragraphs
        )

    def test_generate_docx_themed(self, tmp_path: Path) -> None:
        test_md = "# Executive CV\n\n## Summary\n- High impact leadership."
        out_exec = tmp_path / "exec.docx"
        out_comp = tmp_path / "comp.docx"
        assert generate_docx(test_md, str(out_exec), template="executive")
        assert generate_docx(test_md, str(out_comp), template="compact")
        assert out_exec.exists()
        assert out_comp.exists()
        exec_doc = Document(str(out_exec))
        assert any(run.font.name == "Arial" for p in exec_doc.paragraphs for run in p.runs)

    def test_generate_docx_sets_proofing_language_from_locale(self, tmp_path: Path) -> None:
        out_gb = tmp_path / "uk.docx"
        assert generate_docx("# Sample CV\n\n- Modernised platform.", str(out_gb), language_locale="en-GB")
        with zipfile.ZipFile(out_gb) as zf:
            styles_xml = zf.read("word/styles.xml").decode("utf-8")
        assert 'w:val="en-GB"' in styles_xml
        assert 'w:val="en-US"' not in styles_xml

    def test_generate_docx_failure(self) -> None:
        res = generate_docx("# Simple MD", "")
        assert not res

    def test_cli_directory_out(self, tmp_path: Path) -> None:
        test_md = "# Title\n\nContent"
        input_file = tmp_path / "My_CV.md"
        input_file.write_text(test_md, encoding="utf-8")
        out_dir = tmp_path / "docx_outputs"
        out_dir.mkdir(parents=True, exist_ok=True)

        with patch("sys.argv", ["doc-gen", "--input", str(input_file), "--out", str(out_dir), "--format", "docx"]):
            doc_cli_main()

        expected_file = out_dir / "My_CV.docx"
        assert expected_file.exists()

    def test_normalize_markdown_tables(self) -> None:
        raw_md = (
            "## Key Skills\n"
            "| Cloud Strategy | DevOps |\n"
            "| :--- | :--- |\n"
            "| Multi-Cloud (AWS, Azure) | Kubernetes |\n"
            "| FinOps | Terraform |\n\n"
            "| Languages |\n"
            "| :--- |\n"
            "| **English:** Proficient (C2) |\n"
            "| **Romanian:** Native |\n"
        )
        normalized = normalize_markdown_tables(raw_md)
        assert "| :--- |" not in normalized
        assert "- **Cloud Strategy:** Multi-Cloud (AWS, Azure), FinOps" in normalized
        assert "- **DevOps:** Kubernetes, Terraform" in normalized
        assert "- **English:** Proficient (C2)" in normalized
        assert "- **Romanian:** Native" in normalized

    def test_render_ats_markdown_from_structured_cv(self) -> None:
        sample_json = """{
          "contact": {
            "full_name": "Brad Vrabete",
            "location": "Netherlands",
            "phone": "+31 63 121 7786",
            "email": "bvrabete@gmail.com",
            "linkedin_url": "linkedin.com/in/bvrabete"
          },
          "professional_summary": "Executive cloud leader.",
          "skill_categories": [
            {"category": "Cloud Strategy", "skills": ["AWS", "Azure", "GCP"]}
          ],
          "experience_roles": [
            {
              "title": "Senior Software Engineering Manager",
              "organization": "Virgin Media",
              "location": "Limerick, Ireland",
              "dates_display": "Apr 2024 – Present",
              "employment_type": "Permanent",
              "scope_summary": "Directed cloud transformation.",
              "bullets": ["Architected/deployed GitOps platform reducing latency by 80%."],
              "technologies": ["Kubernetes", "ArgoCD"]
            }
          ],
          "earlier_career_roles": [
            {
              "title": "Platform Architect & Technical Lead",
              "organization": "Intel Corporation",
              "location": "Shannon, Ireland",
              "dates_display": "Sep 2007 – Jul 2017",
              "employment_type": "Permanent",
              "bullets": ["Directed systems architecture across 12 engineers."]
            }
          ],
          "languages": [
            {"language": "English", "proficiency": "Proficient", "cefr": "C2"}
          ]
        }"""
        structured, md = parse_and_render_structured_cv(sample_json, region="netherlands")
        assert structured is not None
        assert "# Brad Vrabete" in md
        assert "[bvrabete@gmail.com](mailto:bvrabete@gmail.com)" in md
        assert "[linkedin.com/in/bvrabete](https://linkedin.com/in/bvrabete)" in md
        assert "## Key Skills\n- **Cloud Strategy:** AWS, Azure, GCP" in md
        assert "### Senior Software Engineering Manager\n**Virgin Media** | Limerick, Ireland | Apr 2024 - Present" in md
        assert "Architected and deployed GitOps platform" in md
        assert "- **Technologies:** Kubernetes, ArgoCD" in md
        assert (
            "### Platform Architect & Technical Lead\n"
            "**Intel Corporation** | Shannon, Ireland | Sep 2007 - Jul 2017" in md
        )
        assert "## Languages\n- **English:** Full Professional Proficiency (C2)" in md
