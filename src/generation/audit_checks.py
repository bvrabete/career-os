"""Deterministic pre-audit structural checks and strict Python pass-gate enforcement for node_auditor."""

import logging
import re
from typing import Any

from generation.cv_renderer import validate_no_cv_placeholders
from generation.formatting import robust_json_loads
from schemas.wiki_models import AuditOutput

logger = logging.getLogger(__name__)

MIN_AUDIT_PASS_SCORE = 75
_PIPE_TABLE_SEP_RE = re.compile(r"^\|\s*:?-{2,}:?\s*\|")
_MANGLED_ZERO_RUN_RE = re.compile(r"(?:^|\s)0{3},?0{3,}\b")
_BANNED_CLICHE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Spearheaded", re.compile(r"\bspearheaded\b", re.IGNORECASE)),
    ("Proven track record", re.compile(r"\bproven track record\b", re.IGNORECASE)),
    ("Orchestrated", re.compile(r"\borchestrated\b", re.IGNORECASE)),
    ("Synergized", re.compile(r"\bsynergized\b", re.IGNORECASE)),
    ("Visionary", re.compile(r"\bvisionary\b", re.IGNORECASE)),
    ("Paradigm", re.compile(r"\bparadigm\b", re.IGNORECASE)),
)


def _count_role_bullet_overflows(draft_cv: str, max_pages: int) -> list[str]:
    """Return rewrite directives for any ### role exceeding the per-role bullet cap."""
    role1_cap = 4 if max_pages == 1 else (6 if max_pages >= 3 else 5)
    other_cap = 3 if max_pages == 1 else 4
    issues: list[str] = []

    current_role = ""
    role_idx = -1
    bullet_count = 0

    def _flush() -> None:
        if not current_role:
            return
        cap = role1_cap if role_idx == 0 else other_cap
        if bullet_count > cap:
            issues.append(
                f"Role '{current_role}' has {bullet_count} bullets (max {cap} for {max_pages}-page budget); "
                "prune to the highest-signal JD-aligned achievements."
            )

    in_experience = False
    for raw_line in draft_cv.splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            _flush()
            current_role = ""
            bullet_count = 0
            in_experience = line[3:].strip().lower() == "work experience"
        elif in_experience and line.startswith("### "):
            _flush()
            role_idx += 1
            current_role = line[4:].strip()
            bullet_count = 0
        elif in_experience and current_role and line.startswith(("- ", "* ")):
            lowered = line.lower()
            if not lowered.startswith(("- **technologies:**", "- **skills & tools:**")):
                bullet_count += 1

    _flush()
    return issues


def run_deterministic_audit_checks(draft_cv: str, max_pages: int = 2) -> list[str]:
    """Run deterministic structural and hygiene checks on a drafted Markdown CV."""
    if not draft_cv or not draft_cv.strip():
        return ["Draft CV is empty."]

    issues: list[str] = []
    try:
        validate_no_cv_placeholders(draft_cv)
    except ValueError as exc:
        issues.append(f"PLACEHOLDER ERROR: {exc}")

    if any(_PIPE_TABLE_SEP_RE.match(line.strip()) for line in draft_cv.splitlines()):
        issues.append("Markdown pipe table detected; replace tables with ATS-safe categorized bullet lists.")

    found_cliches = [label for label, pat in _BANNED_CLICHE_PATTERNS if pat.search(draft_cv)]
    if found_cliches:
        issues.append(
            f"Banned AI cliche(s) detected ({', '.join(found_cliches)}); replace with grounded, factual action verbs."
        )

    if _MANGLED_ZERO_RUN_RE.search(draft_cv):
        issues.append("Mangled numeric/currency value detected (e.g. '0000000' or '000,000'); restore exact amount.")

    issues.extend(_count_role_bullet_overflows(draft_cv, max_pages=max_pages))
    return issues


def evaluate_audit_result(
    feedback: str,
    draft_cv: str,
    max_pages: int = 2,
    min_pass_score: int = MIN_AUDIT_PASS_SCORE,
) -> tuple[bool, dict[str, Any], list[str], str]:
    """
    Parse Auditor LLM output and enforce strict Python pass-gate invariants:
    - Recomputes total_score from dimension sub-scores.
    - Rejects any CV with computed total_score < min_pass_score, non-empty checklist,
      or deterministic structural/placeholder/bullet-overflow violations.
    - Never treats substring 'PASS' inside non-JSON critique text (e.g. 'does NOT PASS') as a pass.
    """
    deterministic_issues = run_deterministic_audit_checks(draft_cv, max_pages=max_pages)
    json_str = feedback.strip()
    if "```" in json_str:
        fence_start = json_str.find("```")
        line_end = json_str.find("\n", fence_start + 3)
        content_start = line_end + 1 if line_end != -1 else fence_start + 3
        fence_end = json_str.find("```", content_start)
        if fence_end != -1:
            json_str = json_str[content_start:fence_end].strip()

    try:
        raw_audit = robust_json_loads(json_str)
        audit_obj = AuditOutput.model_validate(raw_audit)
        score_obj = audit_obj.ats_score
        raw_score_dict = raw_audit.get("ats_score", {}) if isinstance(raw_audit, dict) else {}
        has_sub_scores = isinstance(raw_score_dict, dict) and any(
            k in raw_score_dict for k in ("skills_match", "outcomes_impact", "domain_context")
        )
        computed_total = (
            score_obj.skills_match.score + score_obj.outcomes_impact.score + score_obj.domain_context.score
            if has_sub_scores
            else score_obj.total_score
        )
        ats_score = score_obj.model_dump()
        ats_score["total_score"] = computed_total

        checklist = list(audit_obj.rewrite_checklist)
        for det in deterministic_issues:
            if det not in checklist:
                checklist.append(det)

        is_pass = bool(audit_obj.is_pass and computed_total >= min_pass_score and not checklist)
        if not is_pass and not checklist:
            checklist.append(
                f"Computed ATS score ({computed_total}/100) is below the minimum pass threshold "
                f"({min_pass_score}/100); strengthen JD alignment and quantified impact."
            )

        stored_feedback = "PASS" if is_pass else (
            "REWRITE REQUIRED:\n" + "\n".join(f"- [ ] {item}" for item in checklist)
        )
        return is_pass, ats_score, checklist, stored_feedback
    except Exception as exc:
        logger.warning("Failed to parse structured auditor JSON: %s. Falling back to raw text.", exc)
        is_exact_pass = feedback.strip().upper() == "PASS" and not deterministic_issues
        if is_exact_pass:
            return True, {}, [], "PASS"
        return False, {}, deterministic_issues, feedback
