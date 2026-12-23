"""
Standalone Markdown to PDF/DOCX Document Generator Command Line Interface.
Allows converting compiled CV Markdown files into styled PDF or Word (.docx) documents.
"""

import argparse
import logging
import sys
from pathlib import Path

from docx_generator import generate_docx
from kb_config import set_wiki_dir
from pdf_generator import generate_pdf
from utils import validate_path

logger = logging.getLogger(__name__)


def _configure_stdio_utf8() -> None:
    """Reconfigure stdout/stderr to UTF-8 when supported."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _resolve_doc_format(args: argparse.Namespace) -> str:
    """Determine output format from explicit flag or --out extension."""
    if args.format:
        return str(args.format)
    if args.out and Path(args.out).suffix.lower() == ".docx":
        return "docx"
    return "pdf"


def _resolve_cli_output_path(args: argparse.Namespace, input_path: Path, doc_format: str) -> Path:
    """Validate and resolve the target output file path."""
    if not args.out:
        return validate_path(input_path.with_suffix(f".{doc_format}"))
    output_path = validate_path(args.out)
    if output_path.is_dir() or args.out.endswith(("/", "\\")) or not output_path.suffix:
        output_path = output_path / f"{input_path.stem}.{doc_format}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def main() -> None:
    """
    Main execution routine for the Markdown to Document generator CLI.
    """
    _configure_stdio_utf8()

    parser = argparse.ArgumentParser(description="Standalone Markdown to PDF/DOCX Document Generator")
    parser.add_argument("--input", required=True, help="Path to the Markdown file")
    parser.add_argument(
        "--out",
        help="Output path for the compiled document (defaults to input path with designated extension)",
    )
    parser.add_argument(
        "--format",
        choices=["pdf", "docx"],
        help="Output format (defaults to 'pdf' or is inferred from the --out extension)",
    )
    parser.add_argument(
        "--template",
        help="Document template or theme ('base', 'executive', 'compact', or path to CSS)",
    )
    parser.add_argument(
        "--wiki-dir",
        "--llm-wiki",
        dest="wiki_dir",
        help="Path to the llm-wiki folder (defaults to PATHS.WIKI_DIR in config.yaml)",
    )

    args = parser.parse_args()

    if args.wiki_dir:
        set_wiki_dir(args.wiki_dir)

    # Validate input path
    try:
        input_path = validate_path(args.input)
    except ValueError as e:
        print(f"❌ {e}", file=sys.stderr)
        sys.exit(1)

    if not input_path.exists():
        print(f"❌ Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    doc_format = _resolve_doc_format(args)

    try:
        output_path = _resolve_cli_output_path(args, input_path, doc_format)
    except ValueError as e:
        print(f"❌ {e}", file=sys.stderr)
        sys.exit(1)

    md_content = input_path.read_text(encoding="utf-8")

    if doc_format == "pdf":
        # Resolve CSS template
        template_path = args.template
        if template_path:
            try:
                template_path = str(validate_path(template_path))
            except ValueError as e:
                print(f"❌ {e}", file=sys.stderr)
                sys.exit(1)

        success = generate_pdf(md_content, str(output_path), template_path)
    else:
        success = generate_docx(md_content, str(output_path), template=args.template)

    if success:
        print(f"✅ Document generated successfully: {output_path}")
    else:
        print(f"❌ {doc_format.upper()} generation failed.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()
