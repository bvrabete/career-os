"""Validated output persistence helpers for the CV generation CLI."""

import argparse
import dataclasses
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

from generation.jd_normalizer import build_normalized_jd_markdown
from kb_config import get_output_dir
from pdf_generator import generate_pdf
from docx_generator import generate_docx
from utils import slugify_path_segment, validate_path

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
    """Persist the synthesis, CV, normalized JD, selected evidence, and advisory review."""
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

    dossier_dir = safe_synthesis_path.parent
    _save_stage1_analysis(dossier_dir, final_state)
    _save_selection_manifest(dossier_dir, final_state)
    _save_hr_critique(dossier_dir, final_state)
    _save_normalized_jd(dossier_dir, final_state, source_file=str(args.jd))
    return out_path


def _resolve_output_path(args: argparse.Namespace, jd_filename: str) -> Path:
    """Resolve and validate either the explicit CV path or configured output directory."""
    if not args.out:
        return validate_path(validate_path(get_output_dir()) / jd_filename)
    out_path = validate_path(args.out)
    is_directory = out_path.is_dir() or args.out.endswith(("/", "\\")) or not out_path.suffix
    return validate_path(out_path / jd_filename) if is_directory else out_path


def _save_stage1_analysis(dossier_dir: Path, final_state: dict[str, Any]) -> None:
    """Write complete Stage 1 (1A + 1B + 1C + metadata) handoff into the application dossier."""
    stage1_keys = (
        "job_analysis",
        "requirements",
        "excluded_unverified_requirements",
        "eligibility_constraints",
        "traceability_warnings",
        "strategy_decision",
        "stage1_run_metadata",
    )
    payload = {key: final_state[key] for key in stage1_keys if key in final_state}
    if not payload:
        return
    out_path = validate_path(dossier_dir / "stage1_analysis.json")
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, cls=EnhancedJSONEncoder), encoding="utf-8")
    logger.info("Stage 1 analysis saved to %s", out_path)


def save_failed_stage1_snapshot(
    jd_path: str | Path,
    partial_state: dict[str, Any],
    wiki_dir: Path | None,
    error: Exception,
    root_dir: Path = Path("conductor/stage1-runs"),
) -> Path | None:
    """Preserve Stage 1 partial state on gate failure outside <wiki_dir>/applications/ for zero-token inspection."""
    stage1_keys = (
        "job_description",
        "job_analysis",
        "requirements",
        "excluded_unverified_requirements",
        "eligibility_constraints",
        "traceability_warnings",
        "strategy_decision",
        "stage1_run_metadata",
        "strategy_override",
        "track_override",
    )
    payload = {key: partial_state[key] for key in stage1_keys if key in partial_state}
    if not any(k in payload for k in ("job_analysis", "requirements", "strategy_decision")):
        return None

    jd_slug = slugify_path_segment(Path(jd_path).stem, fallback="failed-run")
    target_dir = validate_path(root_dir / jd_slug / "failed")
    if wiki_dir is not None:
        apps_dir = validate_path(wiki_dir / "applications")
        if target_dir == apps_dir or apps_dir in target_dir.parents:
            raise ValueError(f"Failed Stage 1 snapshot must not be written inside {apps_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%SZ")
    snap_path = validate_path(target_dir / f"{ts}_stage1_failed_snapshot.json")
    payload["jd_source_path"] = str(jd_path)
    payload["failure_reason"] = str(error)
    snap_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, cls=EnhancedJSONEncoder), encoding="utf-8")
    return snap_path


def _save_selection_manifest(dossier_dir: Path, final_state: dict[str, Any]) -> None:
    """Write selected evidence and selection rationale into the application dossier."""
    manifest = final_state.get("selection_manifest")
    if not manifest:
        return
    manifest_path = validate_path(dossier_dir / "selection_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, cls=EnhancedJSONEncoder), encoding="utf-8")
    logger.info("Selection Manifest saved to %s", manifest_path)


def _save_hr_critique(dossier_dir: Path, final_state: dict[str, Any]) -> None:
    """Write the complete advisory HR/ATS critique into the application dossier."""
    critique = str(final_state.get("hr_review_critique") or "").strip()
    if not critique:
        return
    critique_path = validate_path(dossier_dir / "hr_review.md")
    critique_path.write_text(_render_hr_review_markdown(critique), encoding="utf-8")
    logger.info("HR/ATS review critique saved to %s", critique_path)


def _save_normalized_jd(dossier_dir: Path, final_state: dict[str, Any], source_file: str = "") -> None:
    """Write the normalized frontmattered job description into the application dossier."""
    raw_jd = str(final_state.get("job_description_raw") or final_state.get("job_description") or "").strip()
    if not raw_jd:
        return
    jd_path = validate_path(dossier_dir / "jd.md")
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
