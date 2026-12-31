import argparse
from datetime import datetime
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any

from generation import build_graph
from generation.jd_normalizer import extract_distilled_jd_body
from ingestion.bootstrapping import is_wiki_initialized
from kb_config import get_wiki_dir, set_wiki_dir
from tools.crm import record_application
from utils import slugify_path_segment, validate_path
from generate_cv_output import (
    EnhancedJSONEncoder,
    compile_optional_formats,
    save_failed_stage1_snapshot,
    save_outputs,
)

logger = logging.getLogger("cv_gen")
SUGGESTION_STR = "💡 Suggestion:"


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for the CV generator."""
    args_parser = argparse.ArgumentParser(description="Agentic AI CV Generator")
    args_parser.add_argument("--jd", required=True, help="Path to the Job Description text file")
    args_parser.add_argument(
        "--out", default=None, help="Output path for the Markdown CV (defaults to LLM-Wiki synthesis folder if omitted)"
    )
    args_parser.add_argument(
        "--wiki-dir", help="Path to the llm-wiki folder (defaults to PATHS.WIKI_DIR in config.yaml)"
    )
    args_parser.add_argument(
        "--strategy",
        default=None,
        help="Location strategy override ('ireland', 'emea', 'us-tech', 'germany', 'netherlands', etc.)",
    )
    args_parser.add_argument(
        "--track",
        default=None,
        help="Career track override ('engineering-management', 'staff-principal', 'executive', 'startup-founding-engineer', 'general-engineering')",
    )
    args_parser.add_argument(
        "--template",
        help="Document template/theme to use ('base', 'executive', 'compact', or path to CSS)",
    )
    args_parser.add_argument(
        "--interactive", action="store_true", help="Deprecated; HR/ATS review findings are advisory"
    )
    args_parser.add_argument(
        "--generate-pdf",
        action="store_true",
        help="Automatically generate PDF CV from Markdown using final stylesheet",
    )
    args_parser.add_argument(
        "--generate-docx", action="store_true", help="Automatically generate Word (docx) CV from Markdown"
    )
    args_parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level for console output (default: INFO)",
    )
    args_parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose DEBUG logging",
    )
    return args_parser.parse_args()


def _parse_synthesis_metadata(file_path: Path) -> dict[str, str]:
    """Parse status and created date from an existing synthesis file's frontmatter."""
    metadata = {"status": "", "created": ""}
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception:
        return metadata

    if not content.startswith("---"):
        return metadata

    end_idx = content.find("---", 3)
    if end_idx == -1:
        return metadata

    frontmatter = content[3:end_idx]
    for line in frontmatter.splitlines():
        if ":" not in line:
            continue
        parts = line.split(":", 1)
        key = parts[0].strip().lower()
        if key not in metadata:
            continue
        metadata[key] = parts[1].strip()

    return metadata


def _setup_logging(log_level: str = "INFO") -> None:
    """Configures the root logging handlers and logging levels."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)

    root_logger.handlers.clear()

    file_handler = logging.FileHandler(log_dir / "generation_run.log", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s - [%(levelname)s] - %(name)s - %(message)s"))
    root_logger.addHandler(file_handler)

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    root_logger.addHandler(console_handler)

    for noisy_lib in ["httpx", "httpcore", "openai", "urllib3", "google", "google_genai"]:
        logging.getLogger(noisy_lib).setLevel(logging.WARNING)


def _load_job_description(args: argparse.Namespace) -> str | None:
    """Validates the JD file and returns its content, or None if not found."""
    if args.wiki_dir:
        set_wiki_dir(args.wiki_dir)

    jd_path = validate_path(args.jd)
    if not jd_path.exists():
        logger.error("Job Description file not found at %s", jd_path)
        return None

    with open(jd_path, "r", encoding="utf-8") as f:
        return f.read()


def _triage_pipeline_exception(e: Exception) -> None:
    """Analyzes pipeline exception and logs user-friendly suggestion triage."""
    err_msg = str(e).lower()
    logger.error("Pipeline failed with exception: %s", e)

    if any(keyword in err_msg for keyword in ["api_key", "unauthorized", "credentials", "401"]):
        logger.info("%s", SUGGESTION_STR)
        logger.info("   Your API keys might be invalid or expired.")
        logger.info(
            "   - Verify that OPENAI_API_KEY and GEMINI_API_KEY are correctly set in your environment or .env file."
        )

    elif any(keyword in err_msg for keyword in ["connection", "timeout", "rate limit", "429"]):
        logger.info("%s", SUGGESTION_STR)
        logger.info("   Network connection timeout or API rate limits exceeded.")
        logger.info("   - Wait a moment and retry.")
        logger.info("   - Check if Ollama is running (`curl http://localhost:11434`) if you are using local models.")

    elif any(keyword in err_msg for keyword in ["model not found", "not found", "does not exist", "pull"]):
        logger.info("%s", SUGGESTION_STR)
        logger.info("   The specified local model was not found in Ollama.")
        logger.info(
            "   - Run `ollama pull <model_name>` (e.g., `ollama pull qwen2.5:7b`) to download the required model."
        )
        logger.info("   - Check the MODEL_NAME settings in your config.yaml.")

    else:
        logger.info("%s", SUGGESTION_STR)
        logger.info(
            "   - Double-check your config.yaml configuration and ensure that local services "
            "(like Ollama) are fully operational."
        )
        logger.info("   - Review your log files or run with verbose logging for more details.")


def _resolve_synthesis_path(
    company_clean: str, role_clean: str, today_str: str, is_generic: bool = False
) -> tuple[Path, str]:
    """Find or construct the nested dossier CV path (applications/{company} or wiki/synthesis/generic)."""
    base_dir = (
        get_wiki_dir() / "wiki" / "synthesis" / "generic"
        if is_generic
        else get_wiki_dir() / "applications" / company_clean
    )
    base_dir.mkdir(parents=True, exist_ok=True)

    existing_path: Path | None = None
    created_date = today_str

    for dossier in sorted(base_dir.glob(f"*-{role_clean}")):
        candidate_cv = dossier / "cv.md"
        if not candidate_cv.is_file():
            continue
        meta = _parse_synthesis_metadata(candidate_cv)
        if meta.get("status") == "Generated":
            existing_path = candidate_cv
            if meta.get("created"):
                created_date = meta["created"]
            break

    if existing_path:
        logger.info("Reusing active 'Generated' dossier: %s", existing_path.parent.name)
        return existing_path, created_date

    dossier_dir = base_dir / f"{today_str}-{role_clean}"
    dossier_dir.mkdir(parents=True, exist_ok=True)
    return dossier_dir / "cv.md", created_date


def _save_and_compile_outputs(
    args: argparse.Namespace,
    final_state: dict[str, Any],
    synthesis_path: Path,
    created_date: str,
    today_str: str,
) -> None:
    """Formats and writes the final CV draft and its synthesis file, then compiles other outputs."""
    draft = final_state.get("draft_cv", "")
    draft = re.sub(r"^(#{1,6})\s+#{1,6}\s+", r"\1 ", draft, flags=re.MULTILINE)
    final_state["draft_cv"] = draft
    company = final_state.get("target_organization_slug", "unknown-company")
    role = final_state.get("target_role", "unknown-role")
    track_val = final_state.get("target_track") or "engineering-management"
    location_val = final_state.get("target_region", "general")

    synthesis_content = f"""---
type: synthesis
title: "Tailored CV for {role} at {company}"
track: {track_val}
location_strategy: {location_val}
target_role: "{role}"
target_organization: "[[{company}]]"
status: Generated
created: {created_date}
updated: {today_str}
---

{draft}
"""

    out_path = save_outputs(args, draft, final_state, synthesis_path, synthesis_content)
    logger.info(
        "Evidence validation: %s",
        final_state.get("evidence_validation", {}).get("status", "missing"),
    )
    logger.info("HR/ATS review status (advisory): %s", final_state.get("hr_review_status", "missing"))
    compile_optional_formats(args, draft, out_path, final_state)

    try:
        dossier_dir = validate_path(synthesis_path.parent)
        dossier_dir.mkdir(parents=True, exist_ok=True)
        if final_state.get("long_draft"):
            (dossier_dir / "long-matching-draft.json").write_text(
                json.dumps(final_state["long_draft"], indent=2, cls=EnhancedJSONEncoder),
                encoding="utf-8",
            )
        if final_state.get("ats_scorecard"):
            (dossier_dir / "audit-scorecard.json").write_text(
                json.dumps(final_state["ats_scorecard"], indent=2, cls=EnhancedJSONEncoder),
                encoding="utf-8",
            )
    except Exception as dossier_err:
        logger.debug("Could not write application dossier: %s", dossier_err)

    ats_score = None
    ats_card = final_state.get("ats_scorecard")
    if isinstance(ats_card, dict) and "total_score" in ats_card:
        ats_score = ats_card["total_score"]

    pdf_file = str(out_path.with_suffix(".pdf")) if args.generate_pdf else None
    docx_file = str(out_path.with_suffix(".docx")) if args.generate_docx else None

    if final_state.get("posting_organization_type") == "generic_profile":
        logger.info("Generic CV profile detected; skipping CRM registry (applications.yaml).")
        return

    crm_record = {
        "company": company,
        "job_title": role,
        "date": today_str,
        "status": "drafted",
        "strategy": final_state.get("strategy_info", ""),
        "ats_score": ats_score,
        "output_markdown": str(out_path),
        "output_pdf": pdf_file,
        "output_docx": docx_file,
    }
    try:
        record_application(get_wiki_dir(), crm_record)
        logger.info("Application logged to CRM registry: %s", get_wiki_dir() / "applications" / "applications.yaml")
    except Exception as ex:
        logger.warning("Failed to record application to CRM: %s", ex)


def _print_node_feedback(node_name: str, node_state: dict[str, Any]) -> None:
    """Logs user-facing status for an individual executed node."""
    if node_name == "job_analyzer":
        role = node_state.get("target_role", "N/A")
        company = node_state.get("archive_organization_slug") or node_state.get("target_organization_slug", "N/A")
        logger.info("  🔍 [Stage 1A: Job Analyzer] Role: '%s' | Archive Org: '%s'", role, company)
    elif node_name == "requirement_extractor":
        extracted_reqs = [r for r in (node_state.get("requirements") or []) if isinstance(r, dict)]
        verified = sum(1 for r in extracted_reqs if r.get("eligible_for_selection"))
        excluded = len(node_state.get("excluded_unverified_requirements") or [])
        eligs = len(node_state.get("eligibility_constraints") or [])
        logger.info(
            "  📋 [Stage 1B: Requirement Extractor] %d/%d quote-verified (%d excluded), %d eligibility gates",
            verified,
            len(extracted_reqs),
            excluded,
            eligs,
        )
    elif node_name == "strategy_selector":
        dec = node_state.get("strategy_decision") or {}
        logger.info(
            "  🧭 [Stage 1C: Strategy Selector] Location: '%s' (%s) | Track: '%s' (%s)",
            dec.get("target_region"),
            dec.get("location_status"),
            dec.get("target_track"),
            dec.get("track_status"),
        )
    elif node_name == "retriever":
        exps = len(node_state.get("selected_entries") or node_state.get("retrieved_experiences") or [])
        skills = len(node_state.get("skills_entries", []))
        logger.info("  📦 [Node B: Retriever] Completed -> Selected %d experiences, %d skills", exps, skills)
    elif node_name == "requirement_mapper":
        reqs = len(node_state.get("requirements", []))
        cands = len(node_state.get("candidate_evidence", []))
        logger.info(
            "  🎯 [Requirement Mapper] Extracted %d JD requirements, normalized %d candidate items", reqs, cands
        )
    elif node_name == "evidence_selector":
        manifest = node_state.get("selection_manifest") or {}
        sel_ev = len(manifest.get("selected_evidence", []))
        cov = manifest.get("coverage_summary", {}).get("total_coverage", 0.0)
        logger.info(
            "  🧮 [Evidence Selector] Selected %d evidence items (Total Requirement Coverage: %.1f%%)",
            sel_ev,
            cov * 100,
        )
    elif node_name == "drafter":
        draft_len = len(node_state.get("draft_cv", ""))
        logger.info("  ✍️ [Node C: Drafter] Completed -> Draft CV generated (%d chars)", draft_len)
    elif node_name == "refiner":
        feedback = node_state.get("refiner_feedback", "")
        status_msg = "Page budget exceeded -> routing to compressor" if feedback else "Page budget OK"
        logger.info("  📐 [Refiner Guard] %s", status_msg)
    elif node_name == "compressor":
        pass_num = node_state.get("compression_count", 1)
        logger.info("  🗜️ [Compressor] Applied compression pass %d/2", pass_num)
    elif node_name == "auditor":
        score = node_state.get("ats_scorecard", {}).get("total_score", "N/A")
        status = node_state.get("hr_review_status", "review_required")
        logger.info("  🧐 [HR/ATS Review] Advisory status: %s | ATS Score: %s/100", status, score)
    elif node_name == "evidence_validator":
        validation = node_state.get("evidence_validation", {})
        logger.info(
            "  🔎 [Evidence Validator] Passed %d role bullets against %d selected evidence records",
            validation.get("role_bullet_count", 0),
            validation.get("selected_evidence_count", 0),
        )


def _execute_pipeline_with_feedback(
    app: Any,
    inputs: dict[str, Any],
    collected_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Executes the graph with live step-by-step progress logging."""
    logger.info("⏳ Executing Agentic Graph Pipeline (Streaming Step Feedback)...")
    final_state: dict[str, Any] = collected_state if collected_state is not None else dict(inputs)
    if collected_state is not None:
        final_state.update(inputs)

    for step_output in app.stream(inputs):
        for node_name, node_state in step_output.items():
            if isinstance(node_state, dict):
                final_state.update(node_state)
                _print_node_feedback(node_name, node_state)

    return final_state


def main() -> None:
    """
    Main entry point orchestrating state execution and error recovery.
    """
    args = parse_arguments()
    log_level = "DEBUG" if args.verbose else args.log_level
    _setup_logging(log_level)

    if args.wiki_dir:
        set_wiki_dir(args.wiki_dir)

    wiki_dir = get_wiki_dir()
    if not is_wiki_initialized(wiki_dir):
        logger.error(
            "The wiki at '%s' is not initialized. Please run: 'uv run kb-init --wiki-dir %s' first.",
            wiki_dir,
            wiki_dir,
        )
        return

    jd_content = _load_job_description(args)
    if jd_content is None:
        return

    # Use args.jd to print actual file name from argparse namespace
    jd_name = Path(args.jd).name
    logger.info("🚀 Initializing LangGraph CV Generator Pipeline against `%s`...", jd_name)
    app = build_graph()

    inputs = {
        "job_description": extract_distilled_jd_body(jd_content),
        "job_description_raw": jd_content,
        "iteration_count": 0,
        "compression_count": 0,
        "max_iterations": 3,
        "strategy_override": args.strategy,
        "track_override": args.track,
        "interactive": args.interactive,
    }

    partial_state: dict[str, Any] = {}
    try:
        final_state = _execute_pipeline_with_feedback(app, inputs, collected_state=partial_state)
    except Exception as e:
        snap = save_failed_stage1_snapshot(args.jd, partial_state, wiki_dir, e)
        _triage_pipeline_exception(e)
        if snap is not None:
            logger.info("💾 Preserved Stage 1 failed-run snapshot for inspection: %s", snap)
            logger.info(
                "💡 Test overrides (0 LLM tokens): uv run stage1-review --step 1c --from-step1a %s --strategy <slug> --track <slug>",
                snap,
            )
            logger.info("ℹ️ Note: re-running `cv-gen` or `stage1-review --step 1a/1b` starts new LLM calls.")
        logger.info("🧹 Gracefully exiting...")
        sys.exit(1)

    company: str = final_state.get("target_organization_slug", "unknown-company")
    role: str = final_state.get("target_role", "unknown-role")

    company_clean = slugify_path_segment(company, max_len=24, fallback="unknown-company")
    role_clean = slugify_path_segment(role, max_len=36, fallback="unknown-role")
    today_str = datetime.now().date().isoformat()

    is_generic = final_state.get("posting_organization_type") == "generic_profile"
    synthesis_path, created_date = _resolve_synthesis_path(company_clean, role_clean, today_str, is_generic=is_generic)
    _save_and_compile_outputs(args, final_state, synthesis_path, created_date, today_str)


if __name__ == "__main__":
    main()
