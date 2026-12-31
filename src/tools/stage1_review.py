"""Standalone Stage 1 review runner with immutable run folders, prompt snapshots, and diffing."""

import argparse
from datetime import datetime, timezone
import difflib
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Literal, cast

from generation.analysis_nodes import (
    ANALYZER_PROMPT_FILE,
    REQUIREMENT_PROMPT_FILE,
    node_job_analyzer,
    node_requirement_extractor,
)
from generation.helpers import load_prompt
from generation.jd_normalizer import RAW_JD_HEADING, extract_distilled_jd_body
from generation.state import CVPipelineState
from generation.strategy_selection import build_strategy_decision
from kb_config import get_wiki_dir
from schemas.analysis_models import JobAnalysis
from tools.stage1_review_render import (
    render_stage1a_markdown,
    render_stage1b_markdown,
    render_stage1c_markdown,
)
from utils import slugify_path_segment, validate_path

logger = logging.getLogger(__name__)

STEP_1A_JSON = "1a_job_analysis.json"
STEP_1A_MD = "1a_job_analysis.md"
STEP_1B_JSON = "1b_requirements.json"
STEP_1B_MD = "1b_requirements.md"
STEP_1C_JSON = "1c_strategy_decision.json"
STEP_1C_MD = "1c_strategy_decision.md"
STAGE1_SUMMARY_MD = "stage1_summary.md"
LATEST_JSON = "latest.json"
PROMPTS_SUBDIR = "prompts"
RUNS_SUBDIR = "runs"
DEFAULT_OUT_DIR = Path("conductor/stage1-runs")
StepChoice = Literal["1a", "1b", "1c", "both", "all"]


def load_jd_text(jd_path: Path) -> str:
    """Read a JD file via validate_path; extract verbatim raw body if given an archived dossier jd.md."""
    safe_path = validate_path(jd_path)
    if not safe_path.is_file():
        raise FileNotFoundError(f"Job description file not found: {safe_path}")
    raw = safe_path.read_text(encoding="utf-8")
    if RAW_JD_HEADING in raw:
        return raw.split(RAW_JD_HEADING, 1)[1].strip()
    if raw.startswith("---"):
        return extract_distilled_jd_body(raw).strip()
    return raw.strip()


def _guard_not_in_wiki_applications(target_dir: Path, wiki_dir: Path | None) -> Path:
    """Validate target_dir and reject any path inside <wiki_dir>/applications/."""
    safe_target = validate_path(target_dir)
    if wiki_dir is None:
        return safe_target
    apps_dir = validate_path(wiki_dir / "applications")
    if safe_target == apps_dir or apps_dir in safe_target.parents:
        raise ValueError(
            f"Stage 1 review outputs must not be written inside the wiki applications directory: {apps_dir}"
        )
    return safe_target


def _short_hash(*parts: str) -> str:
    """Return an 8-character SHA-256 fingerprint across one or more text parts."""
    digest = hashlib.sha256("\n---\n".join(parts).encode("utf-8")).hexdigest()
    return digest[:8]


def _strategy_files_fingerprint(wiki_dir: Path, strategy_override: str | None, track_override: str | None) -> str:
    """Compute a deterministic fingerprint over strategy files and CLI overrides."""
    parts: list[str] = [f"strategy={strategy_override or ''}", f"track={track_override or ''}"]
    strat_root = validate_path(wiki_dir / "wiki" / "strategies")
    if strat_root.is_dir():
        for md_file in sorted(strat_root.rglob("*.md")):
            safe_file = validate_path(md_file)
            parts.append(f"{safe_file.name}:{safe_file.read_text(encoding='utf-8')}")
    return _short_hash(*parts)


def _create_immutable_run_dir(
    jd_root: Path,
    step_label: str,
    fingerprint: str,
    tag: str | None = None,
) -> Path:
    """Allocate a fresh, non-overwriting run directory under <jd_root>/runs/."""
    runs_root = validate_path(jd_root / RUNS_SUBDIR)
    runs_root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%SZ")
    safe_tag = slugify_path_segment(tag, fallback="") if tag and tag.strip() else ""
    parts = [ts, step_label]
    if safe_tag:
        parts.append(safe_tag)
    parts.append(f"p-{fingerprint}")
    base_name = "_".join(parts)

    candidate = validate_path(runs_root / base_name)
    counter = 2
    while candidate.exists():
        candidate = validate_path(runs_root / f"{base_name}-{counter}")
        counter += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _snapshot_prompt(run_dir: Path, prompt_file: str, prompt_text: str) -> Path:
    """Write an exact verbatim copy of a prompt file under <run_dir>/prompts/."""
    prompts_dir = validate_path(run_dir / PROMPTS_SUBDIR)
    prompts_dir.mkdir(parents=True, exist_ok=True)
    dest = validate_path(prompts_dir / prompt_file)
    dest.write_text(prompt_text, encoding="utf-8")
    return dest


def _update_latest_pointer(jd_root: Path, key: str, target_file: Path) -> None:
    """Update <jd_root>/latest.json with a portable relative path to the latest step artifact."""
    pointer_path = validate_path(jd_root / LATEST_JSON)
    current: dict[str, str] = {}
    if pointer_path.is_file():
        loaded = json.loads(pointer_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            current = {str(k): str(v) for k, v in loaded.items()}
    rel_target = target_file.resolve().relative_to(jd_root.resolve()).as_posix()
    current[key] = rel_target
    pointer_path.write_text(json.dumps(current, indent=2, ensure_ascii=False), encoding="utf-8")


def _resolve_latest_pointer(out_dir: Path, jd_stem: str, key: str) -> Path | None:
    """Resolve one pointer key from <out_dir>/<jd_stem>/latest.json if present and existing."""
    jd_root = validate_path(out_dir / jd_stem)
    pointer_path = validate_path(jd_root / LATEST_JSON)
    if not pointer_path.is_file():
        return None
    data = json.loads(pointer_path.read_text(encoding="utf-8"))
    rel = data.get(key) if isinstance(data, dict) else None
    if not rel:
        return None
    resolved = validate_path(jd_root / str(rel))
    return resolved if resolved.is_file() else None


def resolve_latest_step1a(out_dir: Path, jd_stem: str) -> Path:
    """Resolve the latest saved 1a_job_analysis.json path from <out_dir>/<jd_stem>/latest.json."""
    resolved = _resolve_latest_pointer(out_dir, jd_stem, "latest_1a")
    if resolved is None:
        jd_root = validate_path(out_dir / jd_stem)
        raise FileNotFoundError(
            f"No valid 'latest_1a' artifact found under {jd_root}. Run Step 1A first or pass --from-step1a."
        )
    return resolved


def resolve_latest_step1b(out_dir: Path, jd_stem: str) -> Path | None:
    """Resolve latest saved 1b_requirements.json path from latest.json if present; return None otherwise."""
    return _resolve_latest_pointer(out_dir, jd_stem, "latest_1b")


def save_step_state(json_path: Path, state: dict[str, Any]) -> Path:
    """Persist a step's state dictionary as formatted JSON for inspection and downstream chaining."""
    safe_path = validate_path(json_path)
    safe_path.parent.mkdir(parents=True, exist_ok=True)
    safe_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return safe_path


def load_step_state(json_path: Path) -> dict[str, Any]:
    """Load a previously saved step state JSON file to feed into the next pipeline step."""
    safe_path = validate_path(json_path)
    if not safe_path.is_file():
        raise FileNotFoundError(f"Saved step state file not found: {safe_path}")
    parsed = json.loads(safe_path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Saved step state in {safe_path} must be a JSON object.")
    return parsed


def _infer_jd_root_from_1a_json(step1a_json_path: Path) -> Path:
    """Resolve the <out_dir>/<jd-stem> root from a saved 1a_job_analysis.json path."""
    parent = step1a_json_path.resolve().parent
    if parent.parent.name == RUNS_SUBDIR:
        return parent.parent.parent
    return parent


def run_step_1a_and_save(
    jd_path: Path,
    out_dir: Path = DEFAULT_OUT_DIR,
    tag: str | None = None,
    wiki_dir: Path | None = None,
    run_dir: Path | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    """Run Stage 1A (`node_job_analyzer`) into an immutable run folder with verbatim prompt snapshot."""
    jd_text = load_jd_text(jd_path)
    jd_root = _guard_not_in_wiki_applications(out_dir / jd_path.stem, wiki_dir)
    prompt_text = load_prompt(ANALYZER_PROMPT_FILE)

    state_in = cast(CVPipelineState, {"job_description": jd_text, "job_description_raw": jd_text})
    result = node_job_analyzer(state_in)

    target_run_dir = (
        _guard_not_in_wiki_applications(run_dir, wiki_dir)
        if run_dir is not None
        else _create_immutable_run_dir(jd_root, "1a", _short_hash(prompt_text), tag=tag)
    )
    snap_path = _snapshot_prompt(target_run_dir, ANALYZER_PROMPT_FILE, prompt_text)

    state_1a = {
        **dict(result),
        "jd_source_path": str(jd_path),
        "run_id": target_run_dir.name,
        "prompt_snapshot_paths": {ANALYZER_PROMPT_FILE: str(snap_path)},
    }
    json_path = save_step_state(target_run_dir / STEP_1A_JSON, state_1a)
    md_path = validate_path(target_run_dir / STEP_1A_MD)
    md_path.write_text(render_stage1a_markdown(jd_path.name, state_1a), encoding="utf-8")
    _update_latest_pointer(jd_root, "latest_1a", json_path)
    return state_1a, json_path, md_path


def run_step_1b_from_saved_1a(
    step1a_json_path: Path,
    tag: str | None = None,
    wiki_dir: Path | None = None,
    run_dir: Path | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    """Load saved Step 1A JSON, run Stage 1B into a new immutable run folder (or shared folder)."""
    state_1a = load_step_state(step1a_json_path)
    jd_root = _guard_not_in_wiki_applications(_infer_jd_root_from_1a_json(step1a_json_path), wiki_dir)
    prompt_text = load_prompt(REQUIREMENT_PROMPT_FILE)

    result_1b = node_requirement_extractor(cast(CVPipelineState, state_1a))

    target_run_dir = (
        _guard_not_in_wiki_applications(run_dir, wiki_dir)
        if run_dir is not None
        else _create_immutable_run_dir(jd_root, "1b", _short_hash(prompt_text), tag=tag)
    )
    snap_path = _snapshot_prompt(target_run_dir, REQUIREMENT_PROMPT_FILE, prompt_text)
    prior_snaps = dict(state_1a.get("prompt_snapshot_paths") or {})
    prior_snaps[REQUIREMENT_PROMPT_FILE] = str(snap_path)

    combined = {
        **state_1a,
        **dict(result_1b),
        "run_id": target_run_dir.name,
        "parent_step1a_json": str(step1a_json_path),
        "prompt_snapshot_paths": prior_snaps,
    }
    jd_label = Path(str(state_1a.get("jd_source_path") or jd_root.name)).name

    json_path = save_step_state(target_run_dir / STEP_1B_JSON, combined)
    md_path = validate_path(target_run_dir / STEP_1B_MD)
    md_path.write_text(render_stage1b_markdown(jd_label, combined), encoding="utf-8")
    _update_latest_pointer(jd_root, "latest_1b", json_path)
    return combined, json_path, md_path


def run_step_1c_from_saved_1a(
    step1a_json_path: Path,
    strategy_override: str | None = None,
    track_override: str | None = None,
    tag: str | None = None,
    wiki_dir: Path | None = None,
    run_dir: Path | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    """Load saved Step 1B (preferred, includes 1A+1B) or Step 1A JSON and run 0-token Stage 1C."""
    saved_state = load_step_state(step1a_json_path)
    raw_analysis = saved_state.get("job_analysis")
    if not raw_analysis:
        raise ValueError(f"Saved Stage 1 state lacks job_analysis: {step1a_json_path}")
    analysis = JobAnalysis.model_validate(raw_analysis)

    raw_reqs = saved_state.get("requirements")
    reqs = [r for r in raw_reqs if isinstance(r, dict)] if isinstance(raw_reqs, list) else None
    raw_eligs = saved_state.get("eligibility_constraints")
    eligs = [e for e in raw_eligs if isinstance(e, dict)] if isinstance(raw_eligs, list) else None

    resolved_wiki = wiki_dir if wiki_dir is not None else get_wiki_dir()
    jd_root = _guard_not_in_wiki_applications(_infer_jd_root_from_1a_json(step1a_json_path), resolved_wiki)

    decision, loc_chosen, trk_chosen = build_strategy_decision(
        analysis=analysis,
        wiki_dir=resolved_wiki,
        strategy_override=strategy_override,
        track_override=track_override,
        requirements=reqs,
        eligibility_constraints=eligs,
    )

    fp = _strategy_files_fingerprint(resolved_wiki, strategy_override, track_override)
    target_run_dir = (
        _guard_not_in_wiki_applications(run_dir, resolved_wiki)
        if run_dir is not None
        else _create_immutable_run_dir(jd_root, "1c", fp, tag=tag)
    )

    is_1b_input = reqs is not None
    state_1c: dict[str, Any] = {
        "jd_source_path": saved_state.get("jd_source_path"),
        "run_id": target_run_dir.name,
        "parent_step1a_json": str(saved_state.get("parent_step1a_json") or step1a_json_path),
        "parent_step1b_json": str(step1a_json_path) if is_1b_input else None,
        "wiki_dir": str(resolved_wiki),
        "strategy_override": strategy_override,
        "track_override": track_override,
        "strategy_decision": decision.model_dump(),
    }
    if loc_chosen is not None:
        state_1c["target_region"] = loc_chosen.slug
        state_1c["pdf_template"] = loc_chosen.pdf_template
    if trk_chosen is not None:
        state_1c["target_track"] = trk_chosen.slug
    if decision.concurrent_role_policy is not None:
        state_1c["parallel_venture_policy"] = decision.concurrent_role_policy

    jd_label = Path(str(saved_state.get("jd_source_path") or jd_root.name)).name
    json_path = save_step_state(target_run_dir / STEP_1C_JSON, state_1c)
    md_path = validate_path(target_run_dir / STEP_1C_MD)
    md_path.write_text(render_stage1c_markdown(jd_label, state_1c), encoding="utf-8")
    _update_latest_pointer(jd_root, "latest_1c", json_path)
    return state_1c, json_path, md_path


def _unified_file_diff(path_a: Path, path_b: Path, label: str) -> str:
    """Return unified diff between two optional text files."""
    text_a = path_a.read_text(encoding="utf-8").splitlines(keepends=True) if path_a.is_file() else []
    text_b = path_b.read_text(encoding="utf-8").splitlines(keepends=True) if path_b.is_file() else []
    if text_a == text_b:
        return ""
    return "".join(difflib.unified_diff(text_a, text_b, fromfile=f"a/{label}", tofile=f"b/{label}"))


def diff_stage1_runs(run_dir_a: Path, run_dir_b: Path) -> str:
    """Compare saved prompt snapshots and Markdown outputs across two Stage 1 run folders."""
    safe_a = validate_path(run_dir_a)
    safe_b = validate_path(run_dir_b)
    targets = [
        f"{PROMPTS_SUBDIR}/{ANALYZER_PROMPT_FILE}",
        f"{PROMPTS_SUBDIR}/{REQUIREMENT_PROMPT_FILE}",
        STEP_1A_MD,
        STEP_1B_MD,
        STEP_1C_MD,
    ]
    chunks: list[str] = []
    for rel in targets:
        diff_chunk = _unified_file_diff(safe_a / rel, safe_b / rel, rel)
        if diff_chunk:
            chunks.append(diff_chunk.rstrip())
    return "\n\n".join(chunks) if chunks else "No differences between the selected Stage 1 runs."


def _run_shared_stage1_bundle(
    jd_path: Path,
    out_dir: Path,
    include_1c: bool,
    tag: str | None,
    wiki_dir: Path | None,
    strategy_override: str | None,
    track_override: str | None,
) -> Path:
    """Run 1A + 1B (+ optional 1C) into one shared immutable run folder with combined summary."""
    jd_root = _guard_not_in_wiki_applications(out_dir / jd_path.stem, wiki_dir)
    fp = _short_hash(load_prompt(ANALYZER_PROMPT_FILE), load_prompt(REQUIREMENT_PROMPT_FILE))
    step_label = "all" if include_1c else "both"
    shared_dir = _create_immutable_run_dir(jd_root, step_label, fp, tag=tag)
    _, json_1a, md_1a = run_step_1a_and_save(
        jd_path, out_dir=out_dir, tag=tag, wiki_dir=wiki_dir, run_dir=shared_dir
    )
    _, json_1b, md_1b = run_step_1b_from_saved_1a(json_1a, tag=tag, wiki_dir=wiki_dir, run_dir=shared_dir)
    md_parts = [md_1a.read_text(encoding="utf-8"), md_1b.read_text(encoding="utf-8")]
    if include_1c:
        _, _, md_1c = run_step_1c_from_saved_1a(
            json_1b,
            strategy_override=strategy_override,
            track_override=track_override,
            tag=tag,
            wiki_dir=wiki_dir,
            run_dir=shared_dir,
        )
        md_parts.append(md_1c.read_text(encoding="utf-8"))
    summary_path = validate_path(shared_dir / STAGE1_SUMMARY_MD)
    summary_path.write_text("\n---\n\n".join(md_parts), encoding="utf-8")
    return shared_dir


def run_stage1_cli(
    jd_paths: list[Path],
    out_dir: Path = DEFAULT_OUT_DIR,
    step: StepChoice = "both",
    from_step1a: Path | None = None,
    tag: str | None = None,
    wiki_dir: Path | None = None,
    strategy_override: str | None = None,
    track_override: str | None = None,
) -> list[Path]:
    """Execute Stage 1 review step(s) across JD paths or a saved Step 1A JSON handoff."""
    if from_step1a is not None:
        if step == "1c":
            _, json_1c, _ = run_step_1c_from_saved_1a(
                from_step1a,
                strategy_override=strategy_override,
                track_override=track_override,
                tag=tag,
                wiki_dir=wiki_dir,
            )
            return [json_1c.parent]
        _, json_1b, _ = run_step_1b_from_saved_1a(from_step1a, tag=tag, wiki_dir=wiki_dir)
        return [json_1b.parent]

    written_dirs: list[Path] = []
    for jd_path in jd_paths:
        if step == "1a":
            _, json_1a, _ = run_step_1a_and_save(jd_path, out_dir=out_dir, tag=tag, wiki_dir=wiki_dir)
            written_dirs.append(json_1a.parent)
        elif step == "1b":
            saved_1a = resolve_latest_step1a(out_dir, jd_path.stem)
            _, json_1b, _ = run_step_1b_from_saved_1a(saved_1a, tag=tag, wiki_dir=wiki_dir)
            written_dirs.append(json_1b.parent)
        elif step == "1c":
            saved_1b = resolve_latest_step1b(out_dir, jd_path.stem)
            saved_input = saved_1b if saved_1b is not None else resolve_latest_step1a(out_dir, jd_path.stem)
            _, json_1c, _ = run_step_1c_from_saved_1a(
                saved_input,
                strategy_override=strategy_override,
                track_override=track_override,
                tag=tag,
                wiki_dir=wiki_dir,
            )
            written_dirs.append(json_1c.parent)
        else:
            written_dirs.append(
                _run_shared_stage1_bundle(
                    jd_path=jd_path,
                    out_dir=out_dir,
                    include_1c=(step == "all"),
                    tag=tag,
                    wiki_dir=wiki_dir,
                    strategy_override=strategy_override,
                    track_override=track_override,
                )
            )
    return written_dirs


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Stage 1A/1B/1C into immutable run folders with prompt snapshots.")
    p.add_argument("--jd", nargs="*", default=[], help="One or more JD file paths (.txt or .md).")
    p.add_argument("--from-step1a", default=None, help="Saved 1a_job_analysis.json path to resume Step 1B or 1C.")
    p.add_argument(
        "--step",
        choices=("1a", "1b", "1c", "both", "all"),
        default="both",
        help="Stage 1 step(s) to run ('both'=1a+1b, 'all'=1a+1b+1c, '1c'=0-token strategy selection).",
    )
    p.add_argument("--strategy", default=None, help="Optional location strategy override slug/alias for Step 1C.")
    p.add_argument("--track", default=None, help="Optional career-track strategy override slug for Step 1C.")
    p.add_argument("--tag", default=None, help="Optional label for the run folder (e.g. v1-base).")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Root output directory for versioned runs.")
    p.add_argument("--diff", nargs=2, metavar=("RUN_A", "RUN_B"), default=None, help="Diff two run folders.")
    return p.parse_args()


def main() -> None:
    """CLI entrypoint for `uv run stage1-review`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args()
    if args.diff:
        print(diff_stage1_runs(Path(args.diff[0]), Path(args.diff[1])))
        return
    from_1a = Path(args.from_step1a) if args.from_step1a else None
    jd_paths = [Path(p) for p in args.jd]
    if from_1a is None and not jd_paths:
        raise ValueError("Provide --jd <path...>, --from-step1a <json>, or --diff <runA> <runB>.")
    dirs = run_stage1_cli(
        jd_paths=jd_paths,
        out_dir=Path(args.out_dir),
        step=cast(StepChoice, args.step),
        from_step1a=from_1a,
        tag=args.tag,
        wiki_dir=get_wiki_dir(),
        strategy_override=args.strategy,
        track_override=args.track,
    )
    for d in dirs:
        print(f"✅ Saved immutable Stage 1 run under: {d}")


if __name__ == "__main__":
    main()
