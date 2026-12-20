"""
Unit tests for pdf_generator.py and docx_generator.py.
"""

import os
import tempfile
from unittest.mock import MagicMock, patch

from docx_generator import _clean_markdown_wrapper as docx_clean, generate_docx
from pdf_generator import (
    _build_header_html,
    _clean_markdown_wrapper as pdf_clean,
    _extract_frontmatter,
    _resolve_css_path,
    generate_pdf,
)


class TestPdfAndDocxGenerator:
    def test_clean_markdown_wrapper(self):
        """Test stripping markdown code blocks from content."""
        wrapped_md_1 = "```markdown\n# John Doe\nSome content\n```"
        wrapped_md_2 = "```md\n# John Doe\nSome content\n```"
        wrapped_md_3 = "```\n# John Doe\nSome content\n```"
        unwrapped_md = "# John Doe\nSome content"
        mixed_md = "```python\nprint('hello')\n```\n# John\n```bash\necho\n```"

        assert pdf_clean(wrapped_md_1) == "# John Doe\nSome content"
        assert pdf_clean(wrapped_md_2) == "# John Doe\nSome content"
        assert pdf_clean(wrapped_md_3) == "# John Doe\nSome content"
        assert pdf_clean(unwrapped_md) == "# John Doe\nSome content"
        assert pdf_clean(mixed_md) == "```python\nprint('hello')\n```\n# John\n```bash\necho\n```"

        # Do the same for docx_clean
        assert docx_clean(wrapped_md_1) == "# John Doe\nSome content"
        assert docx_clean(wrapped_md_2) == "# John Doe\nSome content"
        assert docx_clean(wrapped_md_3) == "# John Doe\nSome content"
        assert docx_clean(unwrapped_md) == "# John Doe\nSome content"
        assert docx_clean(mixed_md) == "```python\nprint('hello')\n```\n# John\n```bash\necho\n```"

    def test_extract_frontmatter_single(self):
        """Test extracting single YAML frontmatter."""
        content = "---\nname: John Doe\nrole: Engineer\n---\n# Title\nBody text"
        body, metadata = _extract_frontmatter(content)
        assert body == "# Title\nBody text"
        assert metadata == {"name": "John Doe", "role": "Engineer"}

    def test_extract_frontmatter_multiple(self):
        """Test extracting multiple sequential frontmatters (synthesis + cv profile)."""
        content = "---\ntype: synthesis\ntarget_role: Architect\n---\n---\nname: John Doe\n---\n# Title"
        body, metadata = _extract_frontmatter(content)
        assert body == "# Title"
        assert metadata == {"type": "synthesis", "target_role": "Architect", "name": "John Doe"}

    def test_build_header_html(self):
        """Test building HTML header from metadata."""
        metadata = {
            "name": "John Doe",
            "position": "Engineer",
            "email": "john@example.com",
            "phone": "12345"
        }
        header_html = _build_header_html(metadata)
        assert "<h1>John Doe</h1>" in header_html
        assert "Engineer &nbsp;|&nbsp; john@example.com &nbsp;|&nbsp; 12345" in header_html

        # No name
        assert _build_header_html({"position": "Engineer"}) == ""

    @patch("pdf_generator.HTML")
    @patch("pdf_generator.CSS")
    def test_generate_pdf(self, mock_css, mock_html):
        """Test generate_pdf with and without CSS."""
        mock_html_instance = MagicMock()
        mock_html.return_value = mock_html_instance

        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = os.path.join(temp_dir, "test.pdf")
            success = generate_pdf("# Test CV\nWith some text.", pdf_path)
            assert success
            mock_html.assert_called_once()

    def test_generate_docx(self):
        """Test generate_docx successfully creates a document without mocking Inches."""
        with tempfile.TemporaryDirectory() as temp_dir:
            docx_path = os.path.join(temp_dir, "test.docx")
            success = generate_docx("```markdown\n# Test CV\n- Bullet point\n```", docx_path)
            assert success
            assert os.path.exists(docx_path)

    def test_resolve_css_path_themes(self):
        """Test resolving built-in theme names like executive, compact, base."""
        assert _resolve_css_path("base") is not None
        assert _resolve_css_path("executive") is not None
        assert _resolve_css_path("compact") is not None

    @patch("pdf_generator.HTML")
    def test_generate_pdf_preserves_cuddled_lists_and_underscores(self, mock_html):
        """Ensure cuddled bullets after role metadata render as <ul><li> and snake_case keeps underscores."""
        mock_html_instance = MagicMock()
        mock_html.return_value = mock_html_instance

        md = (
            "### Principal Engineer\n"
            "**Northstar Systems** | Utrecht, Netherlands | Apr 2024 - Present\n"
            "- Deployed container_memory_working_set_bytes alerts.\n"
            "- Built automated CI/CD pipelines.\n"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = os.path.join(temp_dir, "test.pdf")
            assert generate_pdf(md, pdf_path)

        html_arg = mock_html.call_args.kwargs["string"]
        assert "<ul>" in html_arg
        assert "<li>Deployed container_memory_working_set_bytes alerts.</li>" in html_arg
        assert "<em>" not in html_arg
