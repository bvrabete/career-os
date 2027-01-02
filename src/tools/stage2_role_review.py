"""Standalone reproducible CLI (`stage2-role-review`) for Stage 2A single-role evidence assessment."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
from pathlib import Path
import re
from typing import Any

from generation.role_assessment import (
    ASSESSOR_PROMPT_FILE,
    ASSESSOR_STEP_NAME,
    assess_single_role,
    classify_failure_kind,
    get_assessor_prompt_text_and_hash,
)
from generation.role_assessment_bundle import (
    build_role_assessment_bundle,
    copy_bundle_source_snapshots,
)
from generation.state import JobRequirement
from kb_config import get_step_config_summary, get_wiki_dir, set_wiki_dir
from schemas.assessment_models import (
    RoleAssessmentInputBundle,
    RoleAssessmentOutput,
    Stage2FailedFeasibilityRecord,
)
from tools.stage2_role_review_render import (
    render_failed_feasibility_markdown,
    render_role_assessment_markdown,
)
from utils import validate_path

logger = logging.getLogger(__name__)
DEFAULT_STAGE2_OUTPUT_ROOT = Path("conductor/stage2-runs")


def _slugify_tag(raw: str | None) -> str:
    if not raw:
        return ""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw.strip()).strip("-_")
    return cleaned[:40]


def _ensure_outside_wiki_applications(output_root: Path, wiki_dir: Path) -> None:
    """Guard against writing Stage 2 review artifacts inside <wiki_dir>/applications/."""
    apps_dir = (wiki_dir / "applications").resolve()
    resolved_out = output_root.resolve()
    if resolved_out == apps_dir or apps_dir in resolved_out.parents:
        raise ValueError(
            f"Stage 2 review output directory '{resolved_out}' cannot reside inside wiki applications directory '{apps_dir}'."
        )


def _derive_jd_stem(step1b_path: Path, payload: dict[str, Any]) -> str:
    """Derive a clean JD directory stem from the pinned Step 1B path or target employer/role."""
    parts = step1b_path.resolve().parts
    if "stage1-runs" in parts:
        idx = parts.index("stage1-runs")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    org = str(payload.get("archive_organization_slug") or payload.get("target_organization_slug") or "jd")
    role = str(payload.get("target_role") or "role")
    return _slugify_tag(f"{org}-{role}".lower()) or "jd-run"


def load_pinned_step1b_requirements(
    step1b_path: Path,
) -> tuple[list[JobRequirement], dict[str, Any], str, str, str]:
    """Load pinned 1b_requirements.json and return (verified_reqs, job_context, raw_json, sha256, jd_stem)."""
    safe_path = validate_path(step1b_path)
    if not safe_path.exists():
        raise FileNotFoundError(f"Pinned Step 1B requirements file not found: {safe_path}")
    raw_text = safe_path.read_text(encoding="utf-8")
    payload = json.loads(raw_text)
    if not isinstance(payload, dict):
        raise ValueError(f"Pinned Step 1B file must contain a JSON object: {safe_path}")

    raw_reqs = payload.get("requirements")
    if not isinstance(raw_reqs, list) or not raw_reqs:
        raise ValueError(f"Pinned Step 1B file contains no requirements: {safe_path}")

    verified: list[JobRequirement] = []
    for item in raw_reqs:
        req = JobRequirement.model_validate(item)
        if req.eligible_for_selection:
            verified.append(req)
    if not verified:
        raise ValueError(f"Pinned Step 1B file contains zero verified eligible requirements: {safe_path}")

    job_context = {
        "target_role": payload.get("target_role"),
        "target_employer_name": payload.get("target_employer_name"),
        "job_family": payload.get("job_family"),
        "industry_domain": payload.get("industry_domain"),
        "career_stream": payload.get("career_stream"),
        "career_level": payload.get("career_level"),
        "target_persona": payload.get("target_persona"),
        "jd_sha256": sha256(str(payload.get("job_description") or "").encode("utf-8")).hexdigest(),
    }
    step1b_sha = sha256(raw_text.encode("utf-8")).hexdigest()
    jd_stem = _derive_jd_stem(safe_path, payload)
    return verified, job_context, raw_text, step1b_sha, jd_stem


def _create_immutable_run_dir(
    output_root: Path,
    jd_stem: str,
    role_slug: str,
    prompt_hash: str,
    tag: str | None = None,
) -> tuple[Path, str]:
    now_utc = datetime.now(timezone.utc)
    ts_slug = now_utc.strftime("%Y-%m-%d_%H%M%SZ")
    ts_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    tag_part = f"_{_slugify_tag(tag)}" if _slugify_tag(tag) else ""
    base_name = f"{ts_slug}_2a{tag_part}_p-{prompt_hash[:8]}"
    runs_parent = validate_path(output_root / jd_stem / role_slug / "runs")
    runs_parent.mkdir(parents=True, exist_ok=True)
    run_dir = validate_path(runs_parent / base_name)
    suffix = 1
    while run_dir.exists():
        run_dir = validate_path(runs_parent / f"{base_name}_{suffix}")
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir, ts_iso


def run_stage2_role_assessment(
    *,
    from_step1b: Path,
    role_slug: str,
    wiki_dir: Path | None = None,
    output_root: Path = DEFAULT_STAGE2_OUTPUT_ROOT,
    expand_assets: list[str] | None = None,
    include_full_system_context: bool = False,
    tag: str | None = None,
    llm: Any = None,
) -> tuple[Path, RoleAssessmentOutput, RoleAssessmentInputBundle]:
    """Run reproducible Stage 2A assessment, saving complete inputs/snapshots before invoking the LLM."""
    resolved_wiki = validate_path(wiki_dir if wiki_dir is not None else get_wiki_dir())
    safe_output_root = validate_path(output_root)
    _ensure_outside_wiki_applications(safe_output_root, resolved_wiki)

    verified_reqs, job_context, raw_step1b, step1b_sha, jd_stem = load_pinned_step1b_requirements(from_step1b)
    bundle = build_role_assessment_bundle(
        resolved_wiki,
        role_slug,
        expand_assets=expand_assets,
        include_full_system_context=include_full_system_context,
    )
    prompt_text, prompt_hash = get_assessor_prompt_text_and_hash()
    run_dir, ts_iso = _create_immutable_run_dir(safe_output_root, jd_stem, role_slug, prompt_hash, tag)

    # Persist all inputs, snapshots, bundle, and prompt BEFORE invoking the LLM
    step1b_dst = validate_path(run_dir / "inputs" / "1b_requirements.json")
    step1b_dst.parent.mkdir(parents=True, exist_ok=True)
    step1b_dst.write_text(raw_step1b, encoding="utf-8")

    source_hashes = copy_bundle_source_snapshots(resolved_wiki, bundle, run_dir)

    bundle_json_path = validate_path(run_dir / "2a_input_bundle.json")
    bundle_json_path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")

    prompt_dst = validate_path(run_dir / "prompts" / ASSESSOR_PROMPT_FILE)
    prompt_dst.parent.mkdir(parents=True, exist_ok=True)
    prompt_dst.write_text(prompt_text, encoding="utf-8")

    # Resolve step config before calling LLM (fail fast if step is unconfigured when llm is None)
    step_cfg: dict[str, Any] = (
        get_step_config_summary(ASSESSOR_STEP_NAME)
        if llm is None
        else {
            "step": ASSESSOR_STEP_NAME,
            "provider": "injected_test_double",
            "model_name": type(llm).__name__,
            "reasoning_effort": None,
            "config_file": None,
        }
    )

    try:
        output, recorded_step_cfg = assess_single_role(bundle, verified_reqs, job_context, llm=llm)
    except Exception as exc:
        failure_record = Stage2FailedFeasibilityRecord(
            failure_kind=classify_failure_kind(exc),
            role_slug=role_slug,
            step_config=step_cfg,
            total_passages=bundle.total_passages,
            total_chars=bundle.total_chars,
            estimated_tokens=bundle.estimated_tokens,
            source_char_breakdown=bundle.source_char_breakdown,
            error_type=type(exc).__name__,
            error_message=str(exc),
            timestamp_utc=ts_iso,
        )
        validate_path(run_dir / "2a_failed_feasibility.json").write_text(
            failure_record.model_dump_json(indent=2), encoding="utf-8"
        )
        validate_path(run_dir / "2a_failed_feasibility.md").write_text(
            render_failed_feasibility_markdown(failure_record), encoding="utf-8"
        )
        raise

    run_metadata: dict[str, Any] = {
        "timestamp_utc": ts_iso,
        "parent_step1b_json": str(validate_path(from_step1b)),
        "parent_step1b_sha256": step1b_sha,
        "jd_stem": jd_stem,
        "jd_sha256": job_context.get("jd_sha256"),
        "role_slug": role_slug,
        "source_snapshot_hashes": source_hashes,
        "inspection_depth_summary": {a.slug: a.inspection_depth for a in bundle.linked_assets},
        "prompt_file": f"src/prompts/cv_gen/{ASSESSOR_PROMPT_FILE}",
        "prompt_sha256": prompt_hash,
        "step_config": recorded_step_cfg,
    }
    payload_out = {
        "run_metadata": run_metadata,
        "assessment": output.model_dump(),
    }
    validate_path(run_dir / "2a_role_assessment.json").write_text(
        json.dumps(payload_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    validate_path(run_dir / "2a_role_assessment.md").write_text(
        render_role_assessment_markdown(output, bundle, verified_reqs, run_metadata),
        encoding="utf-8",
    )
    return run_dir, output, bundle


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reproducible Stage 2A single-role evidence assessment against a pinned Step 1B file."
    )
    parser.add_argument(
        "--from-step1b",
        required=True,
        help="Path to the pinned saved Step 1B 1b_requirements.json file.",
    )
    parser.add_argument("--role", required=True, help="Canonical wiki experience slug to assess.")
    parser.add_argument("--wiki-dir", default=None, help="Optional override for PATHS.WIKI_DIR.")
    parser.add_argument(
        "--expand-asset",
        action="append",
        default=[],
        help="Repeatable asset slug to expand from context_card_only to full_text.",
    )
    parser.add_argument(
        "--include-full-system-context",
        action="store_true",
        help="Load full verbatim Markdown for all system_context_only case studies instead of context_card_only.",
    )
    parser.add_argument("--tag", default=None, help="Optional run tag appended to the immutable run directory name.")
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_STAGE2_OUTPUT_ROOT),
        help="Root directory for Stage 2A review runs (default: conductor/stage2-runs).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for `uv run stage2-role-review`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args()
    if args.wiki_dir:
        set_wiki_dir(args.wiki_dir)
    try:
        run_dir, output, bundle = run_stage2_role_assessment(
            from_step1b=Path(args.from_step1b),
            role_slug=args.role,
            wiki_dir=Path(args.wiki_dir) if args.wiki_dir else None,
            output_root=Path(args.output_root),
            expand_assets=list(args.expand_asset or []),
            include_full_system_context=bool(args.include_full_system_context),
            tag=args.tag,
        )
    except Exception as exc:
        print(f"❌ Stage 2A assessment failed ({type(exc).__name__}): {exc}")
        if exc.__cause__ is not None:
            print(f"   Cause: {type(exc.__cause__).__name__}: {exc.__cause__}")
        raise SystemExit(1) from None
    print(f"✅ Stage 2A assessment saved to: {run_dir}")
    print(
        f"   Role: {bundle.role_slug} | Passages: {bundle.total_passages} | "
        f"Assessed requirements: {len(output.requirement_assessments)}"
    )
    print(f"   Markdown report: {run_dir / '2a_role_assessment.md'}")


if __name__ == "__main__":
    main()
