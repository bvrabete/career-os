"""One-time and on-demand strategy frontmatter audit and migration CLI (`kb-fix`)."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
import difflib
import logging
import os
from pathlib import Path
import re
from typing import Any
import yaml

from kb_config import get_wiki_dir, set_wiki_dir
from kb_fix_assets import format_asset_fix_report, run_kb_fix_assets
from utils import validate_path

logger = logging.getLogger(__name__)

STRATEGY_LOCATION_TYPE = "strategy-location"
STRATEGY_TRACK_TYPE = "strategy-track"
CANONICAL_CAREER_STREAMS = ("professional_ic", "people_management", "executive", "operations_support")
KEY_IS_FALLBACK = "is_fallback"
KEY_MAX_PAGES = "max_pages"
KEY_PAGE_LIMIT_MODE = "page_limit_mode"
KEY_SECTION_ORDER = "section_order"
KEY_PDF_TEMPLATE = "pdf_template"
KEY_ALIASES = "aliases"
KEY_REGIONS = "regions"
KEY_ORG_CULTURE = "org_culture"
KEY_CONCURRENT_ROLE_POLICY = "concurrent_role_policy"
KEY_CAREER_STREAM = "career_stream"
KEY_CAREER_LEVELS = "career_levels"
VALID_PAGE_LIMIT_MODES = ("preferred", "hard")
VALID_CONCURRENT_ROLE_POLICIES = ("primary_focus", "highlight_ventures")


@dataclass
class StrategyFileMigration:
    """Planned or applied audit/migration result for a single wiki strategy file."""

    path: Path
    kind: str
    structural_changes: list[str] = field(default_factory=list)
    missing_policy_keys: list[str] = field(default_factory=list)
    matching_review_keys: list[str] = field(default_factory=list)
    proposed_alias_stem: str | None = None
    proposed_diff: str = ""
    updated_content: str = ""
    written: bool = False
    unwritable_error: str = ""

    @property
    def has_structural_changes(self) -> bool:
        """Return True when safe structural frontmatter edits are proposed."""
        return bool(self.structural_changes)


@dataclass
class KbFixReport:
    """Aggregated report across all scanned wiki strategy files."""

    wiki_dir: Path
    migrations: list[StrategyFileMigration] = field(default_factory=list)
    written_count: int = 0
    unwritable_paths: list[str] = field(default_factory=list)

    @property
    def unresolved_count(self) -> int:
        """Count files still missing required policy keys or needing matching review."""
        return sum(
            1 for m in self.migrations if m.missing_policy_keys or m.matching_review_keys or m.unwritable_error
        )


def _split_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Split YAML frontmatter and markdown body from a strategy document."""
    match = re.match(r"^---\n(.*?)\n---\s*\n?", raw_text, re.DOTALL)
    if not match:
        return {}, raw_text
    parsed = yaml.safe_load(match.group(1))
    if parsed is None:
        return {}, raw_text[match.end() :]
    if not isinstance(parsed, dict):
        raise ValueError("Strategy YAML frontmatter must be a mapping.")
    return dict(parsed), raw_text[match.end() :]


def _render_strategy_markdown(fm: dict[str, Any], body: str) -> str:
    """Serialize frontmatter dict and body back to canonical YAML/Markdown."""
    fm_yaml = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).strip()
    body_clean = body.lstrip("\n")
    return f"---\n{fm_yaml}\n---\n\n{body_clean}" if body_clean else f"---\n{fm_yaml}\n---\n"


def _build_unified_diff(path: Path, old_text: str, new_text: str) -> str:
    """Build a readable unified diff string between old and proposed strategy content."""
    if old_text == new_text:
        return ""
    lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{path.name}",
        tofile=f"b/{path.name}",
    )
    return "".join(lines)


def _plan_location_migration(path: Path, raw_text: str) -> StrategyFileMigration:
    """Audit one location strategy file and compute safe structural migrations."""
    fm, body = _split_frontmatter(raw_text)
    updated_fm = dict(fm)
    structural_changes: list[str] = []

    if updated_fm.get("type") != STRATEGY_LOCATION_TYPE:
        old_type = updated_fm.get("type")
        updated_fm["type"] = STRATEGY_LOCATION_TYPE
        structural_changes.append(f"type: {old_type!r} -> {STRATEGY_LOCATION_TYPE!r}")

    if "region" in updated_fm and KEY_REGIONS not in updated_fm:
        raw_region = updated_fm.pop("region")
        regions_list = [str(r) for r in raw_region] if isinstance(raw_region, list) else [str(raw_region)]
        updated_fm[KEY_REGIONS] = [r for r in regions_list if r.strip()]
        structural_changes.append("region -> regions (list)")

    missing_policy = _find_missing_location_policy_keys(updated_fm)
    matching_review: list[str] = []
    proposed_alias: str | None = None
    if not isinstance(updated_fm.get(KEY_ALIASES), list) or not updated_fm.get(KEY_ALIASES):
        matching_review.append(KEY_ALIASES)
        proposed_alias = path.stem.replace("strategy-", "").lower()

    updated_content = _render_strategy_markdown(updated_fm, body) if structural_changes else raw_text
    return StrategyFileMigration(
        path=path,
        kind="location",
        structural_changes=structural_changes,
        missing_policy_keys=missing_policy,
        matching_review_keys=matching_review,
        proposed_alias_stem=proposed_alias,
        proposed_diff=_build_unified_diff(path, raw_text, updated_content),
        updated_content=updated_content,
    )


def _find_missing_location_policy_keys(fm: dict[str, Any]) -> list[str]:
    """Identify required location policy keys absent or invalid in YAML frontmatter."""
    missing: list[str] = []
    max_pages = fm.get(KEY_MAX_PAGES)
    if not isinstance(max_pages, int) or isinstance(max_pages, bool) or max_pages <= 0:
        missing.append(KEY_MAX_PAGES)
    page_mode = fm.get(KEY_PAGE_LIMIT_MODE)
    if not isinstance(page_mode, str) or page_mode.strip().lower() not in VALID_PAGE_LIMIT_MODES:
        missing.append(KEY_PAGE_LIMIT_MODE)
    sec_order = fm.get(KEY_SECTION_ORDER)
    if not isinstance(sec_order, list) or not [s for s in sec_order if str(s).strip()]:
        missing.append(KEY_SECTION_ORDER)
    pdf_template = fm.get(KEY_PDF_TEMPLATE)
    if not isinstance(pdf_template, str) or not pdf_template.strip():
        missing.append(KEY_PDF_TEMPLATE)
    if not isinstance(fm.get(KEY_IS_FALLBACK), bool):
        missing.append(KEY_IS_FALLBACK)
    if not isinstance(fm.get(KEY_REGIONS), list) or not fm.get(KEY_REGIONS):
        missing.append(KEY_REGIONS)
    return missing


def _plan_track_migration(path: Path, raw_text: str) -> StrategyFileMigration:
    """Audit one career-track strategy file and compute safe structural migrations."""
    fm, body = _split_frontmatter(raw_text)
    updated_fm = dict(fm)
    structural_changes: list[str] = []

    if updated_fm.get("type") != STRATEGY_TRACK_TYPE:
        old_type = updated_fm.get("type")
        updated_fm["type"] = STRATEGY_TRACK_TYPE
        structural_changes.append(f"type: {old_type!r} -> {STRATEGY_TRACK_TYPE!r}")

    missing_policy = _find_missing_track_policy_keys(updated_fm)
    updated_content = _render_strategy_markdown(updated_fm, body) if structural_changes else raw_text
    return StrategyFileMigration(
        path=path,
        kind="track",
        structural_changes=structural_changes,
        missing_policy_keys=missing_policy,
        proposed_diff=_build_unified_diff(path, raw_text, updated_content),
        updated_content=updated_content,
    )


def _find_missing_track_policy_keys(fm: dict[str, Any]) -> list[str]:
    """Identify required track policy keys absent or invalid in YAML frontmatter."""
    missing: list[str] = []
    org_culture = fm.get(KEY_ORG_CULTURE)
    if not isinstance(org_culture, str) or not org_culture.strip():
        missing.append(KEY_ORG_CULTURE)
    conc_pol = fm.get(KEY_CONCURRENT_ROLE_POLICY)
    if not isinstance(conc_pol, str) or conc_pol.strip().lower() not in VALID_CONCURRENT_ROLE_POLICIES:
        missing.append(KEY_CONCURRENT_ROLE_POLICY)
    stream = fm.get(KEY_CAREER_STREAM)
    if not isinstance(stream, str) or stream.strip() not in CANONICAL_CAREER_STREAMS:
        missing.append(KEY_CAREER_STREAM)
    levels = fm.get(KEY_CAREER_LEVELS)
    if not isinstance(levels, list) or not levels:
        missing.append(KEY_CAREER_LEVELS)
    return missing


def audit_and_plan_strategy_fixes(wiki_dir: Path) -> list[StrategyFileMigration]:
    """Inspect all location and track strategy files under wiki_dir without modifying disk."""
    safe_root = validate_path(wiki_dir)
    strategies_dir = validate_path(safe_root / "wiki" / "strategies")
    migrations: list[StrategyFileMigration] = []

    for subdir, planner in (("locations", _plan_location_migration), ("tracks", _plan_track_migration)):
        folder = validate_path(strategies_dir / subdir)
        if not folder.is_dir():
            continue
        for md_file in sorted(folder.glob("*.md")):
            if md_file.name.startswith("."):
                continue
            safe_file = validate_path(md_file)
            raw_text = safe_file.read_text(encoding="utf-8")
            migrations.append(planner(safe_file, raw_text))
    return migrations


def _parse_interactive_policy_value(key: str, raw_answer: str) -> Any:
    """Parse user-supplied interactive policy input; return None if skipped."""
    cleaned = raw_answer.strip()
    if not cleaned:
        return None
    if key == KEY_MAX_PAGES:
        parsed = int(cleaned)
        if parsed <= 0:
            raise ValueError("max_pages must be a positive integer.")
        return parsed
    if key == KEY_IS_FALLBACK:
        lowered = cleaned.lower()
        if lowered in ("true", "yes", "y"):
            return True
        if lowered in ("false", "no", "n"):
            return False
        raise ValueError("is_fallback must be 'true' or 'false'.")
    if key == KEY_PAGE_LIMIT_MODE:
        lowered = cleaned.lower()
        if lowered not in VALID_PAGE_LIMIT_MODES:
            raise ValueError("page_limit_mode must be 'preferred' or 'hard'.")
        return lowered
    if key == KEY_CONCURRENT_ROLE_POLICY:
        lowered = cleaned.lower()
        if lowered not in VALID_CONCURRENT_ROLE_POLICIES:
            raise ValueError("concurrent_role_policy must be 'primary_focus' or 'highlight_ventures'.")
        return lowered
    if key in (KEY_REGIONS, KEY_ALIASES, KEY_CAREER_LEVELS, KEY_SECTION_ORDER):
        return [tok.strip() for tok in cleaned.split(",") if tok.strip()]
    return cleaned


def _collect_interactive_updates(
    migration: StrategyFileMigration,
    input_fn: Callable[[str], str],
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Prompt the user for missing policy keys and matching-affecting aliases."""
    fm, _body = _split_frontmatter(migration.updated_content)
    remaining_policy: list[str] = []
    for key in migration.missing_policy_keys:
        answer = input_fn(f"[{migration.path.name}] Enter value for required '{key}' (blank to skip): ")
        parsed = _parse_interactive_policy_value(key, answer)
        if parsed is None:
            remaining_policy.append(key)
        else:
            fm[key] = parsed

    remaining_matching: list[str] = []
    for key in migration.matching_review_keys:
        hint = f" (suggested stem: {migration.proposed_alias_stem})" if migration.proposed_alias_stem else ""
        answer = input_fn(
            f"[{migration.path.name}] Confirm comma-separated '{key}'{hint} (affects matching; blank to skip): "
        )
        parsed = _parse_interactive_policy_value(key, answer)
        if parsed is None:
            remaining_matching.append(key)
        else:
            fm[key] = parsed
    return fm, remaining_policy, remaining_matching


def _try_write_strategy(path: Path, content: str) -> str:
    """Write updated content via validate_path; return error message if unwritable."""
    safe_path = validate_path(path)
    if safe_path.exists() and not os.access(safe_path, os.W_OK):
        return f"Path is not writable: {safe_path}"
    try:
        safe_path.write_text(content, encoding="utf-8")
    except OSError as exc:
        return str(exc)
    return ""


def run_kb_fix(
    wiki_dir: Path,
    dry_run: bool = False,
    non_interactive: bool = False,
    input_fn: Callable[[str], str] = input,
) -> KbFixReport:
    """Audit and optionally migrate wiki strategy files with strict writeability and policy safety."""
    safe_wiki = validate_path(wiki_dir)
    migrations = audit_and_plan_strategy_fixes(safe_wiki)
    report = KbFixReport(wiki_dir=safe_wiki, migrations=migrations)

    for mig in migrations:
        raw_original = validate_path(mig.path).read_text(encoding="utf-8")
        if not dry_run and not non_interactive and (mig.missing_policy_keys or mig.matching_review_keys):
            _fm, body = _split_frontmatter(mig.updated_content)
            updated_fm, rem_policy, rem_matching = _collect_interactive_updates(mig, input_fn)
            mig.missing_policy_keys = rem_policy
            mig.matching_review_keys = rem_matching
            mig.updated_content = _render_strategy_markdown(updated_fm, body)
            mig.proposed_diff = _build_unified_diff(mig.path, raw_original, mig.updated_content)

        if dry_run or mig.updated_content == raw_original:
            continue

        err = _try_write_strategy(mig.path, mig.updated_content)
        if err:
            mig.unwritable_error = err
            report.unwritable_paths.append(str(mig.path))
        else:
            mig.written = True
            report.written_count += 1
    return report


def format_kb_fix_report(report: KbFixReport, dry_run: bool = False) -> str:
    """Render a human-readable summary of proposed/applied migrations, missing policy keys, and errors."""
    header = "kb-fix DRY-RUN report" if dry_run else "kb-fix migration report"
    lines = [f"=== {header} ({report.wiki_dir}) ==="]
    for mig in report.migrations:
        status = "written" if mig.written else ("unwritable" if mig.unwritable_error else "audited")
        lines.append(f"- [{mig.kind}] {mig.path.name} ({status})")
        if mig.structural_changes:
            lines.append("  Structural edits: " + "; ".join(mig.structural_changes))
        if mig.missing_policy_keys:
            lines.append("  Missing required policy keys (not inferred): " + ", ".join(mig.missing_policy_keys))
        if mig.matching_review_keys:
            stem_note = f" (candidate stem: '{mig.proposed_alias_stem}')" if mig.proposed_alias_stem else ""
            lines.append(f"  Matching-affecting review required: {', '.join(mig.matching_review_keys)}{stem_note}")
        if mig.unwritable_error:
            lines.append(f"  Write error: {mig.unwritable_error}")
        if mig.proposed_diff:
            lines.append(mig.proposed_diff.rstrip())
    lines.append(
        f"Summary: scanned={len(report.migrations)}, written={report.written_count}, "
        f"unresolved={report.unresolved_count}, unwritable={len(report.unwritable_paths)}"
    )
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit and migrate CareerOS wiki strategies and career assets.")
    parser.add_argument("--wiki-dir", default=None, help="Path to the llm-wiki root directory.")
    parser.add_argument(
        "--scope",
        choices=("strategies", "assets", "all"),
        default="strategies",
        help="Which wiki records to audit/fix (default: strategies).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print proposed YAML diffs without writing files.")
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Do not prompt for missing policy values or aliases; report them as required manual actions.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for `uv run kb-fix`."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args()
    if args.wiki_dir:
        set_wiki_dir(args.wiki_dir)
    wiki_dir = get_wiki_dir()
    if args.scope in ("strategies", "all"):
        report = run_kb_fix(wiki_dir, dry_run=args.dry_run, non_interactive=args.non_interactive)
        print(format_kb_fix_report(report, dry_run=args.dry_run))
    if args.scope in ("assets", "all"):
        asset_report = run_kb_fix_assets(wiki_dir, dry_run=args.dry_run)
        print(format_asset_fix_report(asset_report, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
