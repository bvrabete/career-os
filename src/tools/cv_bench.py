"""CLI tool (`cv-bench`) for side-by-side multi-model / multi-config CV generation benchmarking."""

import argparse
from contextlib import contextmanager
import itertools
import json
import logging
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Iterator

from langchain_core.messages import HumanMessage

from generation.audit_checks import run_deterministic_audit_checks
from generation.formatting import llm_text, load_prompt, robust_json_loads
from generation.graph import build_graph
from generation.state import CVPipelineState
from kb_config import get_model_for_step, get_wiki_dir, set_wiki_dir
from utils import validate_path

logger = logging.getLogger(__name__)

_WORKDAY_DATE_RE = re.compile(
    r"^(?:[A-Z][a-z]{2}\s+)?\d{4}\s-\s(?:Present|(?:[A-Z][a-z]{2}\s+)?\d{4})$"
)


@contextmanager
def _temporary_config_file(config_path: Path) -> Iterator[None]:
    """Temporarily point CONFIG_FILE at config_path and restore previous value on exit."""
    prev = os.environ.get("CONFIG_FILE")
    os.environ["CONFIG_FILE"] = str(config_path.resolve())
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("CONFIG_FILE", None)
        else:
            os.environ["CONFIG_FILE"] = prev


def _count_workday_parsed_roles(draft_md: str) -> tuple[int, int]:
    """Return (parsed_ok, total_roles) using strict Workday 2-line header & ASCII date checks."""
    lines = draft_md.splitlines()
    in_exp = False
    total = 0
    parsed = 0
    for idx, raw in enumerate(lines):
        line = raw.strip()
        if line.startswith("## "):
            in_exp = line[3:].strip().lower() == "work experience"
        elif in_exp and line.startswith("### "):
            total += 1
            title = line[4:].strip()
            meta = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
            parts = [p.strip().strip("*") for p in meta.split("|")]
            company = parts[0] if parts else ""
            has_date = any(_WORKDAY_DATE_RE.match(p) for p in parts[1:])
            if title and company and has_date:
                parsed += 1
    return parsed, total


def _compute_keyword_coverage(draft_md: str, keywords: list[str]) -> float:
    """Compute percentage of target JD keywords present in the rendered CV."""
    clean_kws = [k.strip() for k in keywords if k and k.strip()]
    if not clean_kws:
        return 100.0
    lower_cv = draft_md.lower()
    hits = sum(1 for kw in clean_kws if kw.lower() in lower_cv)
    return round((hits / len(clean_kws)) * 100.0, 1)


def evaluate_draft_metrics(
    config_label: str,
    draft_md: str,
    primary_keywords: list[str],
    max_pages: int,
    elapsed_seconds: float,
    audit_scorecard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Layer 1 deterministic quality, ATS, and performance metrics for a generated CV."""
    bullet_lines = [ln for ln in draft_md.splitlines() if ln.strip().startswith(("- ", "* "))]
    det_issues = run_deterministic_audit_checks(draft_md, max_pages=max_pages)
    parsed_roles, total_roles = _count_workday_parsed_roles(draft_md)
    parse_rate = round((parsed_roles / total_roles) * 100.0, 1) if total_roles else 0.0
    scorecard = audit_scorecard or {}

    return {
        "config": config_label,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "word_count": len(draft_md.split()),
        "bullet_count": len(bullet_lines),
        "role_count": total_roles,
        "workday_parse_rate_pct": parse_rate,
        "pure_ascii": all(ord(ch) < 128 for ch in draft_md),
        "deterministic_issue_count": len(det_issues),
        "deterministic_issues": det_issues,
        "jd_keyword_coverage_pct": _compute_keyword_coverage(draft_md, primary_keywords),
        "auditor_score": int(scorecard.get("total_score", 0) or 0),
    }


def _judge_single_order(
    judge_llm: Any,
    prompt_tmpl: str,
    jd_text: str,
    cfg_a: str,
    draft_a: str,
    cfg_b: str,
    draft_b: str,
) -> tuple[str, str, list[str]]:
    """Invoke the judge LLM on one (A, B) presentation order and map winner back to config label."""
    prompt = (
        prompt_tmpl
        .replace("{job_description}", jd_text)
        .replace("{draft_a}", draft_a)
        .replace("{draft_b}", draft_b)
    )
    raw = llm_text(judge_llm.invoke([HumanMessage(content=prompt)]).content).strip()
    parsed = robust_json_loads(raw)
    raw_winner = str(parsed.get("winner", "TIE")).strip().upper()
    winner = cfg_a if raw_winner == "A" else (cfg_b if raw_winner == "B" else "TIE")
    rationale = str(parsed.get("rationale", "")).strip()
    diffs = [str(x) for x in parsed.get("key_differences", []) if x]
    return winner, rationale, diffs


def run_blind_pairwise_judge(
    jd_text: str,
    drafts_by_config: dict[str, str],
    judge_config_path: Path,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Run swap-order blind A/B judging across all config pairs to eliminate LLM position bias."""
    labels = list(drafts_by_config.keys())
    if len(labels) < 2:
        return []

    rng = random.Random(seed)
    prompt_tmpl = load_prompt("bench_judge.txt")
    verdicts: list[dict[str, Any]] = []

    with _temporary_config_file(judge_config_path):
        judge_llm = get_model_for_step("AUDIT")

    for left, right in itertools.combinations(labels, 2):
        pair_order = [left, right]
        rng.shuffle(pair_order)
        first, second = pair_order[0], pair_order[1]

        w1, r1, d1 = _judge_single_order(
            judge_llm, prompt_tmpl, jd_text, first, drafts_by_config[first], second, drafts_by_config[second]
        )
        w2, r2, d2 = _judge_single_order(
            judge_llm, prompt_tmpl, jd_text, second, drafts_by_config[second], first, drafts_by_config[first]
        )

        if w1 == w2:
            final_winner = w1
            rationale = r1
            diffs = d1
        else:
            final_winner = "TIE (position-inconsistent)"
            rationale = f"Position bias detected: Order 1 picked `{w1}` ({r1}); swapped Order 2 picked `{w2}` ({r2})."
            diffs = d1[:2] + d2[:2]

        verdicts.append({
            "pair": f"{left} vs {right}",
            "winner": final_winner,
            "order_1_winner": w1,
            "order_2_winner": w2,
            "rationale": rationale,
            "key_differences": diffs,
        })

    return verdicts


def render_benchmark_report(
    jd_name: str,
    metrics_list: list[dict[str, Any]],
    verdicts: list[dict[str, Any]] | None = None,
) -> str:
    """Render a concise GitHub-flavored Markdown comparison report across benchmarked configs."""
    lines = [
        f"# CareerOS Model Benchmark Report: `{jd_name}`",
        "",
        "## Layer 1: Deterministic Quality, ATS & Latency Metrics",
        "",
        "| Config | Latency (s) | Words | Roles | Workday Parse % | 7-Bit ASCII | Det. Issues | JD Keyword % | Auditor Score |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in metrics_list:
        ascii_icon = "PASS" if m["pure_ascii"] else "FAIL"
        lines.append(
            f"| `{m['config']}` | {m['elapsed_seconds']} | {m['word_count']} | {m['role_count']} | "
            f"{m['workday_parse_rate_pct']}% | {ascii_icon} | {m['deterministic_issue_count']} | "
            f"{m['jd_keyword_coverage_pct']}% | {m['auditor_score']}/100 |"
        )

    issue_rows = [m for m in metrics_list if m["deterministic_issues"]]
    if issue_rows:
        lines.extend(["", "### Deterministic Gate Findings"])
        for m in issue_rows:
            lines.append(f"- **`{m['config']}`**: " + "; ".join(m["deterministic_issues"]))

    if verdicts:
        lines.extend(["", "## Layer 2: Blind Pairwise Judge Verdicts", ""])
        for v in verdicts:
            lines.append(f"### {v['pair']} -> Winner: `{v['winner']}`")
            if v["rationale"]:
                lines.append(v["rationale"])
            for diff in v.get("key_differences", []):
                lines.append(f"- {diff}")
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def run_benchmark(
    jd_path: Path,
    config_paths: list[Path],
    out_dir: Path,
    wiki_dir: Path | None = None,
    judge_config: Path | None = None,
    strategy_override: str = "",
) -> Path:
    """Execute cv-gen across each config file, save drafts + metrics, and write benchmark_report.md."""
    safe_jd = validate_path(jd_path)
    jd_text = safe_jd.read_text(encoding="utf-8")
    safe_out = validate_path(out_dir)
    safe_out.mkdir(parents=True, exist_ok=True)

    if wiki_dir is not None:
        set_wiki_dir(wiki_dir)

    metrics_list: list[dict[str, Any]] = []
    drafts_by_config: dict[str, str] = {}

    for cfg_path in config_paths:
        safe_cfg = validate_path(cfg_path)
        label = safe_cfg.stem
        logger.info("Benchmarking config '%s' (%s)...", label, safe_cfg)
        start_ts = time.perf_counter()
        with _temporary_config_file(safe_cfg):
            if wiki_dir is None:
                set_wiki_dir(get_wiki_dir())
            graph = build_graph()
            initial_state: CVPipelineState = {
                "job_description": jd_text,
                "strategy_override": strategy_override,
                "iteration_count": 0,
                "interactive": False,
            }
            final_state = graph.invoke(initial_state)
        elapsed = time.perf_counter() - start_ts

        draft_md = str(final_state.get("draft_cv") or "")
        drafts_by_config[label] = draft_md
        draft_file = validate_path(safe_out / f"{label}_cv.md")
        draft_file.write_text(draft_md, encoding="utf-8")

        strategy_meta = final_state.get("strategy_metadata")
        max_pages = int(getattr(strategy_meta, "max_pages", 2) or 2)
        metrics = evaluate_draft_metrics(
            config_label=label,
            draft_md=draft_md,
            primary_keywords=list(final_state.get("primary_keywords") or []),
            max_pages=max_pages,
            elapsed_seconds=elapsed,
            audit_scorecard=dict(final_state.get("ats_scorecard") or {}),
        )
        metrics_list.append(metrics)

    verdicts: list[dict[str, Any]] = []
    if judge_config is not None and len(drafts_by_config) >= 2:
        verdicts = run_blind_pairwise_judge(jd_text, drafts_by_config, validate_path(judge_config))

    report_md = render_benchmark_report(safe_jd.name, metrics_list, verdicts=verdicts)
    report_path = validate_path(safe_out / "benchmark_report.md")
    report_path.write_text(report_md, encoding="utf-8")
    validate_path(safe_out / "benchmark_metrics.json").write_text(
        json.dumps({"metrics": metrics_list, "verdicts": verdicts}, indent=2), encoding="utf-8"
    )
    return report_path


def main() -> None:
    """CLI entrypoint for `uv run cv-bench`."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    parser = argparse.ArgumentParser(description="CareerOS Multi-Config / Multi-Model CV Benchmark CLI")
    parser.add_argument("--jd", required=True, help="Path to target Job Description text/markdown file")
    parser.add_argument("--configs", nargs="+", required=True, help="Two or more config.*.yaml files to benchmark")
    parser.add_argument("--wiki-dir", help="Optional path to external llm-wiki directory")
    parser.add_argument("--out", default="ai-generated-cvs/benchmarks", help="Output directory for drafts & report")
    parser.add_argument("--judge-config", help="Optional config YAML whose STEPS.AUDIT model runs blind A/B judging")
    parser.add_argument("--strategy", default="", help="Optional regional strategy override")
    args = parser.parse_args()

    report_path = run_benchmark(
        jd_path=Path(args.jd),
        config_paths=[Path(c) for c in args.configs],
        out_dir=Path(args.out),
        wiki_dir=Path(args.wiki_dir) if args.wiki_dir else None,
        judge_config=Path(args.judge_config) if args.judge_config else None,
        strategy_override=args.strategy,
    )
    print(f"✨ Benchmark complete! Report saved to: {report_path}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main()
