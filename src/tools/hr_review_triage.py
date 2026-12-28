"""Collect and classify HR/ATS reviews across application dossiers into wiki, code, and JD-gap findings."""

import argparse
from datetime import date, datetime, timedelta
import logging
from pathlib import Path
import re
import sys
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
import yaml

from generation.formatting import invoke_structured_llm, robust_json_loads
from kb_config import get_model_for_step, get_wiki_dir, set_wiki_dir
from schemas.triage_models import (
    FindingCategory,
    LLMTriageBatchOutput,
    ReviewFinding,
    RoleWikiRewriteTarget,
    TriageReport,
)
from utils import extract_wikilink_slug, validate_path

logger = logging.getLogger(__name__)

HR_REVIEW_FILENAME = "hr_review.md"
SCORECARD_FILENAME = "audit-scorecard.json"
DEFAULT_REPORT_FILENAME = "hr-review-triage-report.md"
APPLICATIONS_SUBDIR = "applications"
EXPERIENCES_SUBDIR = "experiences"

_CODE_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"reverse-chronological|reorder work experience|start date", re.I), "role_sort_order", "Fix role chronological sort key in cv_renderer.py."),
    (re.compile(r"square brackets|no-brackets|mailto:|linkedin links", re.I), "markdown_link_format", "Review link rendering and auditor bracket rules."),
    (re.compile(r"verified language|intermediate \(b2\)|proficient \(c1\)", re.I), "language_label_mapping", "Align cv_renderer language normalization with wiki labels."),
    (re.compile(r"uk english|uk spelling|us spelling|standardised|organisation", re.I), "locale_spelling", "Enforce locale spelling consistency in drafter/reviser prompts."),
    (re.compile(r"omits? verified|missing .*skill|key skills.*omit|not.*listed in key skills", re.I), "skills_selection", "Ensure verified JD-matched skills are retained in Key Skills."),
    (re.compile(r"page limit|three-page|three pages|page count|overflow", re.I), "page_budget", "Tune page-budget thresholds or refiner compression."),
)

_JD_GAP_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"not established|not demonstrated|not evidenced|without supporting evidence|without evidence", re.I), "unverified_jd_requirement", "Expected JD gap unless candidate holds undocumented experience."),
)

_WIKI_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"spearheaded|orchestrated|synergized|voice defect", re.I), "banned_voice_in_wiki", "Rewrite raw wiki bullet to remove banned AI buzzwords."),
    (re.compile(r"pack in too many metrics|density of numbers|metric", re.I), "metric_density", "Split or de-densify overloaded bullets in the source wiki role."),
    (re.compile(r"hands-on|coding contribution|coding example|platform governance", re.I), "missing_hands_on_evidence", "Enrich the wiki role with concrete hands-on coding bullets."),
    (re.compile(r"qualifier|scope|sample size|trial", re.I), "missing_scope_qualifier", "Preserve explicit scope and sample-size qualifiers in the wiki role."),
    (re.compile(r"aggregate role header|verified titles|clarify.*title", re.I), "unclear_role_metadata", "Clarify role title or dates in the wiki experience frontmatter."),
    (re.compile(r"vague language|direct contribution|shorter, direct|longer|generic culture", re.I), "vague_or_verbose_bullet", "Rewrite verbose or vague wiki bullets into concise STAR statements."),
)

_KB_INGEST_RULE_MAP: dict[str, str] = {
    "banned_voice_in_wiki": "Normalize banned AI buzzwords (Spearheaded, Orchestrated, Synergized) to direct action verbs during kb-ingest.",
    "metric_density": "Split multi-metric compound bullets into atomic single-outcome achievements during kb-ingest extraction.",
    "missing_hands_on_evidence": "Prompt kb-ingest extractors to preserve hands-on languages, frameworks, and individual coding contributions.",
    "missing_scope_qualifier": "Require kb-ingest to retain scope/sample-size qualifiers (e.g., pilot, production trial, team size) on claims.",
    "unclear_role_metadata": "Validate and disambiguate aggregated role titles and dates during kb-ingest merging.",
    "vague_or_verbose_bullet": "Enforce concise, direct STAR phrasing without generic culture fluff during kb-ingest generation.",
}


def _resolve_vault_and_wiki(wiki_dir: Path) -> tuple[Path, Path]:
    """Return (vault_root, wiki_root) validated via validate_path."""
    validated = validate_path(wiki_dir)
    if validated.name == "wiki":
        return validated.parent, validated
    wiki_sub = validated / "wiki"
    return validated, (wiki_sub if wiki_sub.is_dir() else validated)


def _infer_review_date(folder_name: str, file_path: Path) -> date:
    """Infer review date from YYYY-MM-DD folder prefix, falling back to file mtime."""
    match = re.match(r"^(\d{4}-\d{2}-\d{2})\b", folder_name)
    if match:
        try:
            return date.fromisoformat(match.group(1))
        except ValueError:
            pass
    return datetime.fromtimestamp(file_path.stat().st_mtime).date()


def discover_dossier_reviews(
    wiki_dir: Path, days: int | None = 30
) -> list[tuple[str, str, date, Path]]:
    """Discover review files under applications/, preferring hr_review.md over audit-scorecard.json."""
    vault_root, _ = _resolve_vault_and_wiki(wiki_dir)
    apps_dir = vault_root / APPLICATIONS_SUBDIR
    if not apps_dir.is_dir():
        return []

    cutoff = (date.today() - timedelta(days=days)) if days is not None else None
    found: list[tuple[str, str, date, Path]] = []

    for company_dir in sorted(apps_dir.iterdir()):
        if not company_dir.is_dir():
            continue
        for role_dir in sorted(company_dir.iterdir()):
            if not role_dir.is_dir():
                continue
            review_file = role_dir / HR_REVIEW_FILENAME
            if not review_file.exists():
                review_file = role_dir / SCORECARD_FILENAME
            if not review_file.exists():
                continue
            review_dt = _infer_review_date(role_dir.name, review_file)
            if cutoff is not None and review_dt < cutoff:
                continue
            found.append((company_dir.name, role_dir.name, review_dt, validate_path(review_file)))

    return found


def _extract_sentences(text: str) -> list[str]:
    """Split a justification paragraph into non-trivial sentences."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) >= 15]


def _extract_raw_findings_from_payload(payload: dict[str, Any], is_hr_review: bool) -> tuple[int, bool | None, list[str]]:
    """Return (total_score, passed, raw_finding_texts) from a parsed review or scorecard payload."""
    ats = payload.get("ats_score", payload) if is_hr_review else payload
    if not isinstance(ats, dict):
        ats = {}
    total_score = int(ats.get("total_score", 0) or 0)
    passed = payload.get("pass") if is_hr_review and isinstance(payload.get("pass"), bool) else None

    raw_texts: list[str] = []
    if is_hr_review and isinstance(payload.get("rewrite_checklist"), list):
        for item in payload["rewrite_checklist"]:
            cleaned = str(item).strip()
            if cleaned:
                raw_texts.append(cleaned)

    for axis in ("skills_match", "outcomes_impact", "domain_context"):
        axis_obj = ats.get(axis)
        if not isinstance(axis_obj, dict):
            continue
        just = str(axis_obj.get("justification") or "").strip()
        for sentence in _extract_sentences(just):
            if sentence not in raw_texts:
                raw_texts.append(sentence)

    return total_score, passed, raw_texts


def parse_review_file(review_path: Path) -> tuple[int, bool | None, list[str]]:
    """Parse an hr_review.md or audit-scorecard.json file into score, pass flag, and raw finding strings."""
    content = validate_path(review_path).read_text(encoding="utf-8")
    is_hr_review = review_path.name == HR_REVIEW_FILENAME
    payload = robust_json_loads(content)
    if not isinstance(payload, dict):
        return 0, None, []
    return _extract_raw_findings_from_payload(payload, is_hr_review)


def build_wiki_role_index(wiki_dir: Path) -> dict[str, dict[str, str]]:
    """Index wiki/experiences/*.md files by slug, organization, and title for attribution."""
    _, wiki_root = _resolve_vault_and_wiki(wiki_dir)
    exp_dir = wiki_root / EXPERIENCES_SUBDIR
    index: dict[str, dict[str, str]] = {}
    if not exp_dir.is_dir():
        return index

    for md_file in sorted(exp_dir.glob("*.md")):
        raw = validate_path(md_file).read_text(encoding="utf-8")
        if not raw.startswith("---"):
            continue
        parts = raw.split("---", 2)
        if len(parts) < 3:
            continue
        try:
            fm = yaml.safe_load(parts[1]) or {}
        except Exception:
            continue
        if not isinstance(fm, dict):
            continue
        org_slug = extract_wikilink_slug(fm.get("organization")) or ""
        org_name = org_slug.replace("-", " ").strip()
        rel_path = f"wiki/{EXPERIENCES_SUBDIR}/{md_file.name}"
        index[rel_path] = {
            "slug": md_file.stem,
            "title": str(fm.get("title") or ""),
            "organization": org_name,
        }
    return index


def _match_wiki_files(finding_text: str, role_index: dict[str, dict[str, str]]) -> list[str]:
    """Match a finding's text against indexed wiki experience organizations and slugs."""
    lowered = finding_text.lower()
    matched: list[str] = []
    for rel_path, meta in role_index.items():
        org = meta["organization"].lower()
        slug_words = meta["slug"].replace("-", " ").lower()
        first_token = org.split()[0] if org else ""
        if (org and org in lowered) or (first_token and len(first_token) >= 4 and re.search(rf"\b{re.escape(first_token)}\b", lowered)):
            matched.append(rel_path)
        elif slug_words and slug_words in lowered:
            matched.append(rel_path)
    return sorted(set(matched))


def classify_finding(text: str) -> tuple[FindingCategory, str, str]:
    """Deterministically classify a finding into (category, sub_type, recommended_action)."""
    for pattern, sub_type, action in _WIKI_PATTERNS:
        if pattern.search(text):
            return "wiki_content", sub_type, action
    for pattern, sub_type, action in _CODE_PATTERNS:
        if pattern.search(text):
            return "code_pipeline", sub_type, action
    for pattern, sub_type, action in _JD_GAP_PATTERNS:
        if pattern.search(text):
            return "jd_gap", sub_type, action
    return "wiki_content", "general_evidence_improvement", "Review corresponding wiki experience bullets for clarity and specificity."


def _is_positive_only_sentence(text: str) -> bool:
    """Return True for purely complimentary/non-actionable status sentences."""
    lowered = text.lower()
    positive_markers = (
        r"\b(no role exceeds|no unexplained recent gap|no unsupported skills|"
        r"source-backed (?:outcomes|results) include|are source-backed|major strengths?|"
        r"exceptional keyword coverage|near-perfect match|is a direct match|"
        r"all (?:skills|key skills|technologies and frameworks) listed)\b"
    )
    if re.search(positive_markers, lowered):
        return True
    if lowered.startswith("the cv covers ") and "omit" not in lowered:
        return True
    return False


def _apply_llm_classifications(
    findings: list[ReviewFinding], step_name: str
) -> tuple[list[ReviewFinding], list[str]]:
    """Refine findings and synthesize kb-ingest recommendations via configured LLM step (fail-fast)."""
    if not findings:
        return findings, []
    llm = get_model_for_step(step_name, temperature=0, format="json")
    prompt_path = validate_path(Path(__file__).resolve().parent.parent / "prompts" / "tools" / "review_triage.txt")
    system_prompt = prompt_path.read_text(encoding="utf-8")
    numbered = "\n".join(f"[{idx}] ({f.source_dossier}) {f.text}" for idx, f in enumerate(findings))
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=f"Findings:\n{numbered}")]
    parsed = invoke_structured_llm(llm, LLMTriageBatchOutput, messages)

    by_idx = {c.index: c for c in parsed.classifications}
    updated: list[ReviewFinding] = []
    for idx, finding in enumerate(findings):
        cls = by_idx.get(idx)
        if cls is None:
            updated.append(finding)
        else:
            updated.append(
                finding.model_copy(
                    update={
                        "category": cls.category,
                        "sub_type": cls.sub_type,
                        "recommended_action": cls.recommended_action,
                    }
                )
            )
    return updated, list(parsed.kb_ingest_recommendations)


def _aggregate_role_targets(
    findings: list[ReviewFinding], role_index: dict[str, dict[str, str]]
) -> list[RoleWikiRewriteTarget]:
    """Group wiki_content findings by target wiki experience file."""
    grouped: dict[str, list[ReviewFinding]] = {}
    for f in findings:
        if f.category != "wiki_content":
            continue
        for wf in f.target_wiki_files:
            grouped.setdefault(wf, []).append(f)

    targets: list[RoleWikiRewriteTarget] = []
    for wf, items in grouped.items():
        meta = role_index.get(wf, {})
        targets.append(
            RoleWikiRewriteTarget(
                wiki_file=wf,
                role_title=meta.get("title", ""),
                organization=meta.get("organization", ""),
                finding_count=len(items),
                findings=sorted({i.text for i in items}),
                suggested_actions=sorted({i.recommended_action for i in items if i.recommended_action}),
            )
        )
    targets.sort(key=lambda t: (-t.finding_count, t.wiki_file))
    return targets


def build_triage_report(
    wiki_dir: Path,
    days: int | None = 30,
    use_llm: bool = False,
    step_name: str = "ANALYZE",
) -> TriageReport:
    """Scan dossier reviews, classify findings, and build a structured TriageReport."""
    discovered = discover_dossier_reviews(wiki_dir, days=days)
    role_index = build_wiki_role_index(wiki_dir)
    all_findings: list[ReviewFinding] = []

    for company, role_slug, _dt, review_path in discovered:
        _score, _passed, raw_texts = parse_review_file(review_path)
        dossier_label = f"{company}/{role_slug} ({review_path.name})"
        for text in raw_texts:
            if _is_positive_only_sentence(text):
                continue
            category, sub_type, action = classify_finding(text)
            matched_files = _match_wiki_files(text, role_index)
            all_findings.append(
                ReviewFinding(
                    category=category,
                    sub_type=sub_type,
                    text=text,
                    source_dossier=dossier_label,
                    target_wiki_files=matched_files,
                    recommended_action=action,
                )
            )

    llm_ingest_recs: list[str] = []
    if use_llm:
        all_findings, llm_ingest_recs = _apply_llm_classifications(all_findings, step_name)

    role_targets = _aggregate_role_targets(all_findings, role_index)
    code_issues = [f for f in all_findings if f.category == "code_pipeline"]
    jd_gaps = [f for f in all_findings if f.category == "jd_gap"]

    rule_recs = sorted(
        {
            _KB_INGEST_RULE_MAP[f.sub_type]
            for f in all_findings
            if f.category == "wiki_content" and f.sub_type in _KB_INGEST_RULE_MAP
        }
    )
    combined_recs = list(dict.fromkeys(rule_recs + llm_ingest_recs))

    return TriageReport(
        window_days=days,
        dossiers_scanned=len(discovered),
        reviews_parsed=len(discovered),
        role_rewrite_targets=role_targets,
        code_pipeline_issues=code_issues,
        jd_gaps=jd_gaps,
        kb_ingest_recommendations=combined_recs,
    )


def render_triage_markdown(report: TriageReport) -> str:
    """Render a TriageReport into an actionable Markdown summary."""
    window_label = f"Last {report.window_days} days" if report.window_days is not None else "All time"
    lines = [
        "# HR / ATS Review Triage Report",
        "",
        f"- **Window:** {window_label}",
        f"- **Dossiers scanned:** {report.dossiers_scanned}",
        f"- **Wiki roles flagged for rewrite:** {len(report.role_rewrite_targets)}",
        f"- **Code/pipeline findings:** {len(report.code_pipeline_issues)}",
        f"- **Genuine JD gaps:** {len(report.jd_gaps)}",
        "",
        "## Roles Requiring Wiki Rewrites",
    ]
    if not report.role_rewrite_targets:
        lines.append("_No specific wiki experience files flagged._")
    for target in report.role_rewrite_targets:
        header = f"### `{target.wiki_file}` ({target.finding_count} findings)"
        if target.organization or target.role_title:
            header += f" — {target.organization} ({target.role_title})"
        lines.append(header)
        for act in target.suggested_actions:
            lines.append(f"- **Action:** {act}")
        for f_txt in target.findings:
            lines.append(f"  - {f_txt}")
        lines.append("")

    lines.append("## Code / Pipeline Issues")
    if not report.code_pipeline_issues:
        lines.append("_No code/pipeline issues detected._")
    for issue in report.code_pipeline_issues:
        lines.append(f"- **[{issue.sub_type}]** ({issue.source_dossier}): {issue.text} -> _{issue.recommended_action}_")

    lines.extend(["", "## Genuine JD Gaps"])
    if not report.jd_gaps:
        lines.append("_No JD-only gaps detected._")
    for gap in report.jd_gaps:
        lines.append(f"- ({gap.source_dossier}): {gap.text}")

    lines.extend(["", "## Recommendations for `kb-ingest`"])
    if not report.kb_ingest_recommendations:
        lines.append("_No `kb-ingest` recommendations generated._")
    for rec in report.kb_ingest_recommendations:
        lines.append(f"- {rec}")

    return "\n".join(lines).strip() + "\n"


def run_hr_review_triage(
    wiki_dir: Path,
    days: int | None = 30,
    out_path: Path | None = None,
    use_llm: bool = False,
    step_name: str = "ANALYZE",
) -> Path:
    """Run review triage and write the Markdown report to out_path (or default under applications/)."""
    report = build_triage_report(wiki_dir, days=days, use_llm=use_llm, step_name=step_name)
    vault_root, _ = _resolve_vault_and_wiki(wiki_dir)
    target = validate_path(out_path or (vault_root / APPLICATIONS_SUBDIR / DEFAULT_REPORT_FILENAME))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_triage_markdown(report), encoding="utf-8")
    return target


def main() -> None:
    """CLI entrypoint for uv run hr-review-triage."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    parser = argparse.ArgumentParser(
        description="Collect and classify HR/ATS reviews into wiki rewrite targets, code issues, and kb-ingest inputs."
    )
    parser.add_argument("--wiki-dir", help="Path to llm-wiki folder (defaults to PATHS.WIKI_DIR in config.yaml)")
    parser.add_argument("--days", type=int, default=30, help="Lookback window in days (default: 30)")
    parser.add_argument("--all", action="store_true", help="Scan all reviews regardless of age")
    parser.add_argument("--llm", action="store_true", help="Use configured LLM step for deeper classification")
    parser.add_argument("--step", default="ANALYZE", help="Config STEPS key for --llm mode (default: ANALYZE)")
    parser.add_argument("--out", help="Optional custom output Markdown path")
    args = parser.parse_args()

    if args.wiki_dir:
        set_wiki_dir(args.wiki_dir)
    wiki_dir = get_wiki_dir()
    window_days = None if args.all else args.days
    out_path = Path(args.out) if args.out else None

    report_path = run_hr_review_triage(
        wiki_dir,
        days=window_days,
        out_path=out_path,
        use_llm=args.llm,
        step_name=args.step,
    )
    print(f"✨ HR/ATS review triage report written to: {report_path}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main()
