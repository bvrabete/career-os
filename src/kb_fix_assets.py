"""Safe mechanical dry-run migrations and guided review reporting for wiki career assets (`kb-fix --scope assets`)."""

from dataclasses import dataclass, field
import difflib
import os
from pathlib import Path
from typing import Any
import yaml

from kb_validate import (
    ASSET_FOLDERS,
    FOLDER_TO_FIELD,
    split_markdown_frontmatter,
    validate_wiki_inputs,
)
from schemas.wiki_input_models import (
    VALID_CANDIDATE_ATTRIBUTIONS,
    VALID_DELIVERY_STATUSES,
    compute_markdown_body_sha256,
)
from utils import extract_wikilink_list, extract_wikilink_slug, format_wikilink, format_wikilink_list, validate_path


@dataclass
class AssetFileMigration:
    """Planned or applied mechanical migration and human-review items for one wiki asset file."""

    path: Path
    rel_path: str
    folder: str
    mechanical_changes: list[str] = field(default_factory=list)
    manual_review_items: list[str] = field(default_factory=list)
    proposed_diff: str = ""
    updated_content: str = ""
    written: bool = False
    unwritable_error: str = ""

    @property
    def has_changes(self) -> bool:
        """Return True when mechanical edits are proposed."""
        return bool(self.mechanical_changes)


@dataclass
class AssetFixReport:
    """Aggregated asset migration and review report across the wiki."""

    wiki_dir: Path
    migrations: list[AssetFileMigration] = field(default_factory=list)
    written_count: int = 0
    unwritable_paths: list[str] = field(default_factory=list)

    @property
    def manual_review_count(self) -> int:
        """Count files that still require source-backed human review or failed to write."""
        return sum(1 for m in self.migrations if m.manual_review_items or m.unwritable_error)


def _render_asset_markdown(fm: dict[str, Any], body: str) -> str:
    """Serialize frontmatter dict and body back to canonical YAML/Markdown."""
    fm_yaml = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).strip()
    body_clean = body.lstrip("\n")
    return f"---\n{fm_yaml}\n---\n\n{body_clean}" if body_clean else f"---\n{fm_yaml}\n---\n"


def _build_unified_diff(rel_path: str, old_text: str, new_text: str) -> str:
    """Build a unified diff between original and proposed markdown text."""
    if old_text == new_text:
        return ""
    lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{rel_path}",
        tofile=f"b/{rel_path}",
    )
    return "".join(lines)


def _normalize_top_level_dates(fm: dict[str, Any], changes: list[str]) -> None:
    """Mechanically move top-level start/end keys into dates: {start, end} when dates is null/absent."""
    if fm.get("dates") is not None:
        return
    if "start" not in fm and "end" not in fm:
        return
    start_val = str(fm.pop("start", "") or "").strip()
    end_val = str(fm.pop("end", "") or "").strip()
    if start_val or end_val:
        fm["dates"] = {"start": start_val, "end": end_val or "Present"}
        changes.append(f"normalized top-level start/end -> dates: {{start: {start_val!r}, end: {end_val or 'Present'!r}}}")


def _normalize_wikilink_field(fm: dict[str, Any], key: str, changes: list[str]) -> None:
    """Ensure a scalar wikilink field uses canonical [[slug]] format when present."""
    raw = fm.get(key)
    if not isinstance(raw, str) or not raw.strip():
        return
    slug = extract_wikilink_slug(raw)
    canonical = format_wikilink(slug)
    if canonical and raw.strip() != canonical:
        fm[key] = canonical
        changes.append(f"{key}: {raw!r} -> {canonical!r}")


def _normalize_wikilink_list_field(fm: dict[str, Any], key: str, changes: list[str]) -> None:
    """Ensure a list wikilink field uses canonical [[slug]] strings."""
    raw = fm.get(key)
    if not isinstance(raw, list) or not raw:
        return
    slugs = extract_wikilink_list(raw)
    canonical = format_wikilink_list(slugs)
    if raw != canonical:
        fm[key] = canonical
        changes.append(f"normalized wikilink list '{key}'")


def _extract_declared_experiences(fm: dict[str, Any]) -> list[str]:
    """Return deduplicated experience slugs declared in an asset's own frontmatter."""
    exp_slugs: list[str] = []
    for key in ("related_experience", "tenure"):
        slug = extract_wikilink_slug(fm.get(key))
        if slug and slug not in exp_slugs:
            exp_slugs.append(slug)
    for slug in extract_wikilink_list(fm.get("tenures")):
        if slug and slug not in exp_slugs:
            exp_slugs.append(slug)
    scopes = fm.get("tenure_scopes")
    if isinstance(scopes, list):
        for entry in scopes:
            if isinstance(entry, dict):
                slug = extract_wikilink_slug(entry.get("experience"))
                if slug and slug not in exp_slugs:
                    exp_slugs.append(slug)
    return exp_slugs


def _collect_source_backed_reverse_links(wiki_dir: Path) -> dict[tuple[str, str], list[str]]:
    """Collect authoritative (exp_slug, exp_field) -> [asset_stem] links ONLY from source-backed assets."""
    reverse_map: dict[tuple[str, str], list[str]] = {}
    for folder in ASSET_FOLDERS.values():
        folder_dir = validate_path(wiki_dir / "wiki" / folder)
        if not folder_dir.exists():
            continue
        field = FOLDER_TO_FIELD[folder]
        for path in sorted(folder_dir.glob("*.md")):
            safe_path = validate_path(path)
            fm, _body, err = split_markdown_frontmatter(safe_path.read_text(encoding="utf-8"))
            if err or not fm:
                continue
            sources = fm.get("sources")
            if not (isinstance(sources, list) and any(str(s).strip() for s in sources)):
                continue
            for exp_slug in _extract_declared_experiences(fm):
                reverse_map.setdefault((exp_slug, field), []).append(safe_path.stem)
    return reverse_map


def _asset_keys_by_folder(wiki_dir: Path) -> dict[str, dict[str, set[str]]]:
    """Return folder -> asset_stem -> lowercase lookup keys (stem + id/number)."""
    result: dict[str, dict[str, set[str]]] = {}
    for folder in ASSET_FOLDERS.values():
        folder_map: dict[str, set[str]] = {}
        folder_dir = validate_path(wiki_dir / "wiki" / folder)
        if folder_dir.exists():
            for path in sorted(folder_dir.glob("*.md")):
                safe_path = validate_path(path)
                fm, _body, _err = split_markdown_frontmatter(safe_path.read_text(encoding="utf-8"))
                keys = {safe_path.stem.lower()}
                if fm:
                    for id_key in ("id", "number"):
                        val = str(fm.get(id_key) or "").strip().lower()
                        if val:
                            keys.add(val)
                folder_map[safe_path.stem] = keys
        result[folder] = folder_map
    return result


def _collect_case_study_manual_notes(fm: dict[str, Any], body: str, notes: list[str]) -> None:
    """List factual case-study fields that require human source-backed review (never guessed)."""
    ds = str(fm.get("delivery_status") or "").strip()
    if ds not in VALID_DELIVERY_STATUSES:
        notes.append(f"Confirm delivery_status ({' | '.join(VALID_DELIVERY_STATUSES)}) from raw sources.")
    elif ds in ("mixed", "unknown") and not str(fm.get("status_notes") or "").strip():
        notes.append(f"Add status_notes explaining delivery_status='{ds}'.")

    ca = str(fm.get("candidate_attribution") or "").strip()
    if ca not in VALID_CANDIDATE_ATTRIBUTIONS:
        notes.append(f"Confirm candidate_attribution ({' | '.join(VALID_CANDIDATE_ATTRIBUTIONS)}) from raw sources.")
    elif ca == "unknown" and not str(fm.get("attribution_notes") or "").strip():
        notes.append("Add attribution_notes explaining why candidate_attribution is 'unknown'.")
    elif ca == "system_context_only" and not isinstance(fm.get("context_card"), dict):
        body_hash = compute_markdown_body_sha256(body)
        notes.append(
            "Add source-backed context_card (summary, domains, key_systems, scale_metrics, limitations, "
            f"body_sha256: '{body_hash}')."
        )

    card = fm.get("context_card")
    if isinstance(card, dict):
        actual_hash = compute_markdown_body_sha256(body)
        if str(card.get("body_sha256") or "").strip().lower() != actual_hash:
            notes.append(
                f"context_card is stale: review card contents against body and update body_sha256 to '{actual_hash}'."
            )


def _plan_single_asset_migration(
    path: Path,
    folder: str,
    reverse_links: dict[tuple[str, str], list[str]],
    asset_keys: dict[str, dict[str, set[str]]],
    validation_issues_by_file: dict[str, list[str]],
) -> AssetFileMigration:
    """Compute safe mechanical edits and manual-review items for one wiki asset file."""
    safe_path = validate_path(path)
    rel_path = f"wiki/{folder}/{safe_path.name}"
    raw_text = safe_path.read_text(encoding="utf-8")
    fm, body, yaml_err = split_markdown_frontmatter(raw_text)
    if yaml_err or fm is None:
        return AssetFileMigration(
            path=safe_path,
            rel_path=rel_path,
            folder=folder,
            manual_review_items=[f"Fix invalid YAML frontmatter: {yaml_err}"],
            updated_content=raw_text,
        )

    updated_fm = dict(fm)
    changes: list[str] = []
    manual_notes: list[str] = []

    if folder == "case-studies" and updated_fm.get("type") == "case-study":
        updated_fm["type"] = "case_study"
        changes.append("type: 'case-study' -> 'case_study'")

    _normalize_top_level_dates(updated_fm, changes)
    _normalize_wikilink_field(updated_fm, "organization", changes)
    _normalize_wikilink_field(updated_fm, "related_experience", changes)
    _normalize_wikilink_field(updated_fm, "tenure", changes)

    if folder == "experiences":
        for field_name, asset_folder in ASSET_FOLDERS.items():
            _normalize_wikilink_list_field(updated_fm, field_name, changes)
            existing_slugs = extract_wikilink_list(updated_fm.get(field_name))
            existing_lower = {s.lower() for s in existing_slugs}
            needed = reverse_links.get((safe_path.stem, field_name), [])
            to_add: list[str] = []
            for asset_stem in sorted(set(needed)):
                keys = asset_keys.get(asset_folder, {}).get(asset_stem, {asset_stem.lower()})
                if not (keys & existing_lower):
                    to_add.append(asset_stem)
            if to_add:
                merged = format_wikilink_list([*existing_slugs, *to_add])
                updated_fm[field_name] = merged
                changes.append(
                    f"synced '{field_name}' from source-backed asset frontmatter: +{', '.join(to_add)}"
                )

    if folder == "case-studies":
        _collect_case_study_manual_notes(updated_fm, body, manual_notes)

    for issue_line in validation_issues_by_file.get(rel_path, []):
        if issue_line not in manual_notes:
            manual_notes.append(issue_line)

    updated_content = _render_asset_markdown(updated_fm, body) if changes else raw_text
    diff = _build_unified_diff(rel_path, raw_text, updated_content)
    return AssetFileMigration(
        path=safe_path,
        rel_path=rel_path,
        folder=folder,
        mechanical_changes=changes,
        manual_review_items=manual_notes,
        proposed_diff=diff,
        updated_content=updated_content,
    )


def _try_write_asset(path: Path, content: str) -> str:
    """Write updated asset markdown via validate_path; return error string if unwritable."""
    safe_path = validate_path(path)
    if safe_path.exists() and not os.access(safe_path, os.W_OK):
        return f"Path is not writable: {safe_path}"
    try:
        safe_path.write_text(content, encoding="utf-8")
    except OSError as exc:
        return str(exc)
    return ""


def audit_and_plan_asset_fixes(wiki_dir: Path) -> list[AssetFileMigration]:
    """Audit all experiences and linked assets and compute safe mechanical fixes plus human-review notes."""
    safe_wiki = validate_path(wiki_dir)
    val_report = validate_wiki_inputs(safe_wiki)
    issues_by_file: dict[str, list[str]] = {}
    for issue in val_report.errors:
        issues_by_file.setdefault(issue.file_path, []).append(f"[{issue.rule_code}] {issue.message}")

    reverse_links = _collect_source_backed_reverse_links(safe_wiki)
    asset_keys = _asset_keys_by_folder(safe_wiki)
    migrations: list[AssetFileMigration] = []

    for folder in ("experiences", "case-studies", "projects", "patents", "publications"):
        folder_dir = validate_path(safe_wiki / "wiki" / folder)
        if not folder_dir.exists():
            continue
        for path in sorted(folder_dir.glob("*.md")):
            mig = _plan_single_asset_migration(path, folder, reverse_links, asset_keys, issues_by_file)
            if mig.mechanical_changes:
                synced_msgs = [c for c in mig.mechanical_changes if c.startswith("synced '")]
                if synced_msgs:
                    mig.manual_review_items = [
                        item for item in mig.manual_review_items if not item.startswith("[UNSYNCED_EXPERIENCE_INDEX]")
                    ]
            if mig.mechanical_changes or mig.manual_review_items:
                migrations.append(mig)
    return migrations


def run_kb_fix_assets(wiki_dir: Path, dry_run: bool = False) -> AssetFixReport:
    """Apply safe mechanical fixes (unless dry_run) and report all source-backed human review items."""
    safe_wiki = validate_path(wiki_dir)
    migrations = audit_and_plan_asset_fixes(safe_wiki)
    report = AssetFixReport(wiki_dir=safe_wiki, migrations=migrations)

    for mig in migrations:
        if dry_run or not mig.mechanical_changes:
            continue
        err = _try_write_asset(mig.path, mig.updated_content)
        if err:
            mig.unwritable_error = err
            report.unwritable_paths.append(str(mig.path))
        else:
            mig.written = True
            report.written_count += 1
    return report


def format_asset_fix_report(report: AssetFixReport, dry_run: bool = False) -> str:
    """Render a readable summary of proposed/applied mechanical asset migrations and manual review items."""
    header = "kb-fix assets DRY-RUN report" if dry_run else "kb-fix assets migration report"
    lines = [f"=== {header} ({report.wiki_dir}) ==="]
    for mig in report.migrations:
        status = "written" if mig.written else ("unwritable" if mig.unwritable_error else "audited")
        lines.append(f"- [{mig.folder}] {mig.rel_path} ({status})")
        if mig.mechanical_changes:
            lines.append("  Mechanical edits: " + "; ".join(mig.mechanical_changes))
        for item in mig.manual_review_items:
            lines.append(f"  Manual review required: {item}")
        if mig.unwritable_error:
            lines.append(f"  Write error: {mig.unwritable_error}")
        if mig.proposed_diff:
            lines.append(mig.proposed_diff.rstrip())
    lines.append(
        f"Summary: flagged={len(report.migrations)}, written={report.written_count}, "
        f"manual_review={report.manual_review_count}, unwritable={len(report.unwritable_paths)}"
    )
    return "\n".join(lines)
