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
from kb_config import get_wiki_dir
from utils import slugify_path_segment, validate_path

logger = logging.getLogger(__name__)

STEP_1A_JSON = "1a_job_analysis.json"
STEP_1A_MD = "1a_job_analysis.md"
STEP_1B_JSON = "1b_requirements.json"
STEP_1B_MD = "1b_requirements.md"
STAGE1_SUMMARY_MD = "stage1_summary.md"
LATEST_JSON = "latest.json"
PROMPTS_SUBDIR = "prompts"
RUNS_SUBDIR = "runs"
DEFAULT_OUT_DIR = Path("conductor/stage1-runs")
StepChoice = Literal["1a", "1b", "both"]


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


def resolve_latest_step1a(out_dir: Path, jd_stem: str) -> Path:
    """Resolve the latest saved 1a_job_analysis.json path from <out_dir>/<jd_stem>/latest.json."""
    jd_root = validate_path(out_dir / jd_stem)
    pointer_path = validate_path(jd_root / LATEST_JSON)
    if not pointer_path.is_file():
        raise FileNotFoundError(
            f"No {LATEST_JSON} found under {jd_root}. Run Step 1A first or pass --from-step1a explicitly."
        )
    data = json.loads(pointer_path.read_text(encoding="utf-8"))
    rel_1a = data.get("latest_1a") if isinstance(data, dict) else None
    if not rel_1a:
        raise FileNotFoundError(f"{pointer_path} does not contain 'latest_1a'.")
    resolved = validate_path(jd_root / str(rel_1a))
    if not resolved.is_file():
        raise FileNotFoundError(f"Latest Step 1A artifact not found: {resolved}")
    return resolved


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


def _format_metadata_line(label: str, meta: dict[str, Any]) -> str:
    """Format one concise metadata summary line for a Stage 1 LLM call."""
    sha = str(meta.get("prompt_sha256") or "")[:12]
    return (
        f"- **{label}:** step=`{meta.get('step')}` | model=`{meta.get('provider')}/{meta.get('model_name')}` | "
        f"reasoning=`{meta.get('reasoning_effort')}` | prompt=`{meta.get('prompt_file')}` (`{sha}`) | "
        f"utc=`{meta.get('timestamp_utc')}`"
    )


def render_stage1a_markdown(jd_label: str, state: dict[str, Any]) -> str:
    """Render Step 1A (`job_analysis`) as structured, human-reviewable Markdown."""
    ja = state.get("job_analysis") or {}
    stated = ja.get("stated") or {}
    inferred = ja.get("inferred") or {}
    leadership = inferred.get("leadership") or {}
    meta = (state.get("stage1_run_metadata") or {}).get("job_analyzer") or {}

    resps = stated.get("stated_responsibilities") or []
    uncertain = [
        f"stated.{k}={v!r}" for k, v in stated.items() if v in (None, "unknown", "unspecified")
    ] + [
        f"inferred.{k}={v!r}" for k, v in inferred.items() if v in (None, "unknown", "unspecified")
    ]

    lines = [
        f"# Stage 1A — Job Analysis (`{jd_label}`)",
        "",
        "## Run Metadata",
        f"- **Run ID:** `{state.get('run_id', 'untracked')}`",
        _format_metadata_line("job_analyzer", meta),
        "",
        "## Stated JD Facts",
        f"- **Role:** {stated.get('target_role')}",
        f"- **Employer:** {stated.get('target_employer_name')} (stated slug: `{stated.get('target_organization_slug')}` | archive slug: `{state.get('archive_organization_slug') or state.get('target_organization_slug')}`)",
        f"- **Unnamed Employer Descriptor:** {stated.get('unnamed_employer_descriptor')}",
        f"- **Posting Type:** `{stated.get('posting_organization_type')}` | **Agency:** {stated.get('recruitment_agency_name')}",
        f"- **Host Country:** {stated.get('host_country')} | **Locations:** {stated.get('locations')}",
        f"- **Work Mode:** `{stated.get('work_mode')}` | **Contract:** `{stated.get('employment_contract')}` | **Schedule:** {stated.get('working_schedule')}",
        f"- **Stated Responsibilities ({len(resps)}):**",
        *[f"  {idx}. {resp}" for idx, resp in enumerate(resps, start=1)],
        "",
        "## Technical Leadership vs. People Management",
        f"- **Direct Reports:** `{leadership.get('has_direct_reports')}` | **Role Balance:** `{leadership.get('role_balance')}`",
        f"- **People Management Signals:** {leadership.get('people_management_signals')}",
        f"- **Technical Leadership Signals:** {leadership.get('technical_leadership_signals')}",
        f"- **Assessment Summary:** {leadership.get('assessment_summary')}",
        "",
        "## Inferred Context",
        f"- **Career Stream / Level:** `{inferred.get('career_stream')}` / `{inferred.get('career_level')}`",
        f"- **Employer Archetype:** `{inferred.get('employer_archetype')}`",
        f"- **Job Family / Industry:** {inferred.get('job_family')} / {inferred.get('industry_domain')}",
        f"- **Persona:** {inferred.get('persona')}",
        f"- **Keywords ({len(inferred.get('keywords') or [])}):** {inferred.get('keywords')}",
        f"- **Expectations:** {inferred.get('expectations')}",
        f"- **Interpretation Notes:** {inferred.get('interpretation_notes')}",
        "",
        f"## Explicit Uncertainty Fields ({len(uncertain)})",
        *(["- " + item for item in uncertain] if uncertain else ["- None"]),
        "",
    ]
    return "\n".join(lines)


def _presence_badge(flag: bool | None) -> str:
    """Format a nullable presence-check boolean cleanly."""
    return "—" if flag is None else ("✓" if flag else "✗")


def _count_field(items: list[dict[str, Any]], key: str) -> dict[str, int]:
    """Count occurrences of string values for one key across requirement dicts."""
    counts: dict[str, int] = {}
    for item in items:
        val = str(item.get(key) or "unknown")
        counts[val] = counts.get(val, 0) + 1
    return counts


def _render_requirement_block(req: dict[str, Any]) -> list[str]:
    """Format one requirement entry with Boolean logic, caveats, and multi-passage quotes."""
    elig = "ELIGIBLE" if req.get("eligible_for_selection") else "EXCLUDED"
    sec = _presence_badge(req.get("source_section_verified"))
    lbl = _presence_badge(req.get("employer_label_verified"))
    alts = req.get("alternatives") or []
    alt_suffix = f" | **Alternatives:** {alts}" if alts else ""
    caveat_suffix = f" | **Caveat:** {req.get('caveat')}" if req.get("caveat") else ""
    extra_quotes = req.get("additional_source_texts") or []
    lines = [
        f"### [{req.get('id')}] ({elig}) {req.get('text')}",
        f"- **Stated Level:** `{req.get('stated_requirement_level')}` | **Inferred Priority:** `{req.get('priority')}` (weight: `{req.get('weight')}`) | **Category:** `{req.get('category')}` | **Match Logic:** `{req.get('match_logic', 'all')}`{alt_suffix}{caveat_suffix}",
        f"- **Ownership:** {req.get('required_ownership')} | **Quote Status:** `{req.get('source_quote_status')}` | **Heading (presence):** {sec} (`{req.get('source_section')}`) | **Label (presence):** {lbl} (`{req.get('employer_label_text')}`)",
        f"- **Rationale:** {req.get('importance_rationale')}",
        f"- **Keywords:** {req.get('keywords')}",
        f"- **Quote:** `{req.get('source_text')}`",
    ]
    if extra_quotes:
        lines.append(f"- **Additional Quotes ({len(extra_quotes)}):** " + " | ".join(f"`{q}`" for q in extra_quotes))
    lines.append("")
    return lines


def _render_eligibility_block(item: dict[str, Any]) -> list[str]:
    """Format one eligibility or engagement logistics constraint separately from career requirements."""
    sec = _presence_badge(item.get("source_section_verified"))
    lbl = _presence_badge(item.get("employer_label_verified"))
    return [
        f"- **[{item.get('id')}] (`{item.get('constraint_type')}` | `{item.get('stated_requirement_level')}`)** {item.get('text')} — quote=`{item.get('source_quote_status')}`, heading={sec} (`{item.get('source_section')}`), label={lbl} (`{item.get('employer_label_text')}`): `{item.get('source_text')}`"
    ]


def render_stage1b_markdown(jd_label: str, state: dict[str, Any]) -> str:
    """Render Step 1B (`requirements`, `eligibility_constraints`, and presence-only checks) as Markdown."""
    reqs = [r for r in (state.get("requirements") or []) if isinstance(r, dict)]
    eligs = [e for e in (state.get("eligibility_constraints") or []) if isinstance(e, dict)]
    excluded = [r for r in (state.get("excluded_unverified_requirements") or []) if isinstance(r, dict)]
    warnings = [str(w) for w in (state.get("traceability_warnings") or [])]
    meta_all = state.get("stage1_run_metadata") or {}
    verified = sum(1 for r in reqs if r.get("eligible_for_selection"))

    lines = [
        f"# Stage 1B — Requirement Extraction (`{jd_label}`)",
        "",
        "## Run Metadata",
        f"- **Run ID:** `{state.get('run_id', 'untracked')}`",
    ]
    if state.get("parent_step1a_json"):
        lines.append(f"- **Parent Step 1A JSON:** `{state.get('parent_step1a_json')}`")
    if "job_analyzer" in meta_all:
        lines.append(_format_metadata_line("job_analyzer", meta_all["job_analyzer"]))
    if "requirement_extractor" in meta_all:
        lines.append(_format_metadata_line("requirement_extractor", meta_all["requirement_extractor"]))

    lines.extend([
        "",
        "## Summary",
        f"- **Quote-Verified Eligible:** {verified}/{len(reqs)} ({len(excluded)} excluded from selection) | **Eligibility / Logistics Gates:** {len(eligs)}",
        f"- **Employer-Stated Levels:** {_count_field(reqs, 'stated_requirement_level')}",
        f"- **System-Inferred Priorities:** {_count_field(reqs, 'priority')}",
        "- *Note: Heading and label flags check string presence in the JD only, not semantic applicability.*",
        "",
        "## Extracted Requirements",
    ])
    if verified == 0:
        lines.extend([
            "> **Warning:** 0 quote-verified requirements; inspectable here, but a full pipeline run would stop before evidence mapping.",
            "",
        ])
    for req in reqs:
        lines.extend(_render_requirement_block(req))
    lines.append(f"## Eligibility & Logistics ({len(eligs)})")
    if eligs:
        for item in eligs:
            lines.extend(_render_eligibility_block(item))
    else:
        lines.append("- None stated.")
    lines.append("")
    if warnings:
        lines.extend(["## Traceability Warnings", *[f"- {w}" for w in warnings], ""])
    return "\n".join(lines)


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
    """Load saved Step 1A JSON, run Stage 1B into a new immutable run folder (or shared `both` folder)."""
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
    ]
    chunks: list[str] = []
    for rel in targets:
        diff_chunk = _unified_file_diff(safe_a / rel, safe_b / rel, rel)
        if diff_chunk:
            chunks.append(diff_chunk.rstrip())
    return "\n\n".join(chunks) if chunks else "No differences between the selected Stage 1 runs."


def run_stage1_cli(
    jd_paths: list[Path],
    out_dir: Path = DEFAULT_OUT_DIR,
    step: StepChoice = "both",
    from_step1a: Path | None = None,
    tag: str | None = None,
    wiki_dir: Path | None = None,
) -> list[Path]:
    """Execute Stage 1 review step(s) across JD paths or a saved Step 1A JSON handoff."""
    written_dirs: list[Path] = []
    if from_step1a is not None:
        _, json_1b, _ = run_step_1b_from_saved_1a(from_step1a, tag=tag, wiki_dir=wiki_dir)
        return [json_1b.parent]

    for jd_path in jd_paths:
        if step == "1a":
            _, json_1a, _ = run_step_1a_and_save(jd_path, out_dir=out_dir, tag=tag, wiki_dir=wiki_dir)
            written_dirs.append(json_1a.parent)
        elif step == "1b":
            saved_1a = resolve_latest_step1a(out_dir, jd_path.stem)
            _, json_1b, _ = run_step_1b_from_saved_1a(saved_1a, tag=tag, wiki_dir=wiki_dir)
            written_dirs.append(json_1b.parent)
        else:
            jd_root = _guard_not_in_wiki_applications(out_dir / jd_path.stem, wiki_dir)
            fp = _short_hash(load_prompt(ANALYZER_PROMPT_FILE), load_prompt(REQUIREMENT_PROMPT_FILE))
            shared_dir = _create_immutable_run_dir(jd_root, "both", fp, tag=tag)
            _, json_1a, md_1a = run_step_1a_and_save(
                jd_path, out_dir=out_dir, tag=tag, wiki_dir=wiki_dir, run_dir=shared_dir
            )
            _, _, md_1b = run_step_1b_from_saved_1a(json_1a, tag=tag, wiki_dir=wiki_dir, run_dir=shared_dir)
            summary_path = validate_path(shared_dir / STAGE1_SUMMARY_MD)
            summary_path.write_text(
                md_1a.read_text(encoding="utf-8") + "\n---\n\n" + md_1b.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            written_dirs.append(shared_dir)
    return written_dirs


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Stage 1A/1B into immutable run folders with prompt snapshots.")
    p.add_argument("--jd", nargs="*", default=[], help="One or more JD file paths (.txt or .md).")
    p.add_argument("--from-step1a", default=None, help="Saved 1a_job_analysis.json path to resume Step 1B.")
    p.add_argument("--step", choices=("1a", "1b", "both"), default="both", help="Stage 1 step(s) to run.")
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
    )
    for d in dirs:
        print(f"✅ Saved immutable Stage 1 run under: {d}")


if __name__ == "__main__":
    main()
