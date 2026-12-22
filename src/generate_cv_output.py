"""Validated output persistence helpers for the CV generation CLI."""

import argparse
import dataclasses
import json
import logging
from pathlib import Path
from typing import Any

from generation.jd_normalizer import build_normalized_jd_markdown
from kb_config import get_output_dir
from pdf_generator import generate_pdf
from docx_generator import generate_docx
from utils import validate_path

logger = logging.getLogger("cv_gen")


class EnhancedJSONEncoder(json.JSONEncoder):
    """Serialize dataclasses in pipeline state to dossier JSON."""

    def default(self, value: object) -> Any:
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return dataclasses.asdict(value)
        return super().default(value)


def save_outputs(
    args: argparse.Namespace,
    draft: str,
    final_state: dict[str, Any],
    synthesis_path: Path,
    synthesis_content: str,
) -> Path:
    """Persist the synthesis, CV, context, selected evidence, and advisory review."""
    validation = final_state.get("evidence_validation", {})
    if not isinstance(validation, dict) or validation.get("status") != "role_bullet_provenance_passed":
        raise ValueError("CV export is blocked because role-bullet provenance validation has not passed.")

    safe_synthesis_path = validate_path(synthesis_path)
    safe_synthesis_path.parent.mkdir(parents=True, exist_ok=True)
    safe_synthesis_path.write_text(synthesis_content, encoding="utf-8")
    logger.info("Synthesis archive auto-saved to Wiki: %s", safe_synthesis_path)

    jd_filename = f"{Path(args.jd).stem}.md"
    out_path = _resolve_output_path(args, jd_filename)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(draft, encoding="utf-8")
    logger.info("Build complete! Clean Markdown saved to %s", out_path)

    _save_context(out_path, final_state)
    _save_selection_manifest(out_path, final_state)
    _save_hr_critique(out_path, final_state)
    _save_normalized_jd(out_path, final_state, source_file=str(args.jd))
    return out_path


def _resolve_output_path(args: argparse.Namespace, jd_filename: str) -> Path:
    """Resolve and validate either the explicit CV path or configured output directory."""
    if not args.out:
        return validate_path(validate_path(get_output_dir()) / jd_filename)
    out_path = validate_path(args.out)
    is_directory = out_path.is_dir() or args.out.endswith(("/", "\\")) or not out_path.suffix
    return validate_path(out_path / jd_filename) if is_directory else out_path


def _save_context(out_path: Path, final_state: dict[str, Any]) -> None:
    """Write pipeline state beside the CV for audit and reproduction."""
    context_path = validate_path(out_path.with_name(f"{out_path.stem}_context.json"))
    state_to_save = {key: value for key, value in final_state.items() if key != "draft_cv"}
    context_path.write_text(json.dumps(state_to_save, indent=2, cls=EnhancedJSONEncoder), encoding="utf-8")
    logger.info("Context State saved to %s", context_path)


def _save_selection_manifest(out_path: Path, final_state: dict[str, Any]) -> None:
    """Write selected evidence and selection rationale beside the CV."""
    manifest = final_state.get("selection_manifest")
    if not manifest:
        return
    manifest_path = validate_path(out_path.with_name(f"{out_path.stem}_selection_manifest.json"))
    manifest_path.write_text(json.dumps(manifest, indent=2, cls=EnhancedJSONEncoder), encoding="utf-8")
    logger.info("Selection Manifest saved to %s", manifest_path)


def _save_hr_critique(out_path: Path, final_state: dict[str, Any]) -> None:
    """Write the complete advisory HR/ATS critique beside the CV."""
    critique = str(final_state.get("hr_review_critique") or "").strip()
    if not critique:
        return
    critique_path = validate_path(out_path.with_name(f"{out_path.stem}_hr_review.md"))
    critique_path.write_text(_render_hr_review_markdown(critique), encoding="utf-8")
    logger.info("HR/ATS review critique saved to %s", critique_path)


def _save_normalized_jd(out_path: Path, final_state: dict[str, Any], source_file: str = "") -> None:
    """Write the normalized frontmattered job description beside the CV."""
    raw_jd = str(final_state.get("job_description_raw") or final_state.get("job_description") or "").strip()
    if not raw_jd:
        return
    jd_path = validate_path(out_path.with_name(f"{out_path.stem}_jd.md"))
    jd_path.write_text(build_normalized_jd_markdown(raw_jd, final_state, source_file=source_file), encoding="utf-8")
    logger.info("Normalized Job Description saved to %s", jd_path)


def _render_hr_review_markdown(critique: str) -> str:
    """Store the full structured critique as readable Markdown without assuming valid JSON."""
    try:
        parsed = json.loads(critique)
    except json.JSONDecodeError:
        return f"# HR / ATS Review\n\n{critique.strip()}\n"
    formatted = json.dumps(parsed, indent=2, ensure_ascii=False)
    return f"# HR / ATS Review\n\n```json\n{formatted}\n```\n"


def compile_optional_formats(
    args: argparse.Namespace,
    draft: str,
    out_path: Path,
    final_state: dict[str, Any],
) -> None:
    """Compile PDF and DOCX formats if requested."""
    if args.generate_pdf:
        _compile_pdf(args, draft, out_path, final_state)
    if args.generate_docx:
        _compile_docx(args, draft, out_path, final_state)


def _compile_pdf(args: argparse.Namespace, draft: str, out_path: Path, final_state: dict[str, Any]) -> None:
    """Compile a validated CV draft to PDF."""
    logger.info("Compiling to PDF format...")
    try:
        template = args.template or final_state.get("pdf_template", "templates/base.css")
        pdf_path = validate_path(out_path.with_suffix(".pdf"))
        if generate_pdf(draft, str(pdf_path), template):
            logger.info("Beautiful PDF generated at %s", pdf_path)
        else:
            logger.error("PDF generation failed.")
    except Exception as exc:
        logger.warning("PDF Generation failed: %s", exc)


def _compile_docx(args: argparse.Namespace, draft: str, out_path: Path, final_state: dict[str, Any]) -> None:
    """Compile a validated CV draft to DOCX."""
    logger.info("Compiling to Word (docx) format...")
    try:
        template = args.template or final_state.get("docx_template", "base")
        locale = str(getattr(final_state.get("strategy_metadata"), "language_locale", "") or "") or None
        docx_path = validate_path(out_path.with_suffix(".docx"))
        if generate_docx(draft, str(docx_path), template=template, language_locale=locale):
            logger.info("Clean DOCX generated at %s", docx_path)
        else:
            logger.error("Word (docx) generation failed.")
    except Exception as exc:
        logger.warning("DOCX Generation failed: %s", exc)
