"""Read-only deterministic pre-flight validator (`kb-validate`) for the canonical wiki input contract."""

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
import sys
from typing import Any

from pydantic import ValidationError

from kb_config import get_wiki_dir, set_wiki_dir
from kb_validate_body import (
    split_markdown_frontmatter as split_markdown_frontmatter,
    span_within_tenure,
    validate_case_study_body_and_card,
    validate_multi_tenure_project_body,
    validate_no_trademark_symbols,
)
from schemas.wiki_input_models import (
    StrictCaseStudyFrontmatter,
    StrictExperienceFrontmatter,
    StrictPatentFrontmatter,
    StrictProjectFrontmatter,
    StrictPublicationFrontmatter,
    WikiValidationIssue,
    WikiValidationReport,
)
from utils import extract_wikilink_list, extract_wikilink_slug, validate_path

logger = logging.getLogger(__name__)

ASSET_FOLDERS: dict[str, str] = {
    "case_studies": "case-studies",
    "projects": "projects",
    "patents": "patents",
    "publications": "publications",
}
FOLDER_TO_FIELD: dict[str, str] = {v: k for k, v in ASSET_FOLDERS.items()}


@dataclass
class _ParsedDoc:
    """Loaded wiki markdown file with parsed frontmatter dict and body."""

    path: Path
    rel_path: str
    folder: str
    stem: str
    raw_fm: dict[str, Any] | None
    body: str
    yaml_error: str = ""
    model: Any = None


def _load_folder_docs(wiki_dir: Path, folder: str) -> list[_ParsedDoc]:
    """Load all markdown files from wiki/<folder>/ via validate_path."""
    target_dir = validate_path(wiki_dir / "wiki" / folder)
    if not target_dir.exists():
        return []
    docs: list[_ParsedDoc] = []
    for path in sorted(target_dir.glob("*.md")):
        safe_path = validate_path(path)
        raw_text = safe_path.read_text(encoding="utf-8")
        fm, body, err = split_markdown_frontmatter(raw_text)
        docs.append(
            _ParsedDoc(
                path=safe_path,
                rel_path=f"wiki/{folder}/{safe_path.name}",
                folder=folder,
                stem=safe_path.stem,
                raw_fm=fm,
                body=body,
                yaml_error=err,
            )
        )
    return docs


def _validate_doc_schema(doc: _ParsedDoc, issues: list[WikiValidationIssue]) -> None:
    """Validate a single parsed document's frontmatter schema (and case-study body rules)."""
    if doc.yaml_error or doc.raw_fm is None:
        issues.append(
            WikiValidationIssue(
                severity="error",
                rule_code="INVALID_YAML",
                file_path=doc.rel_path,
                message=doc.yaml_error or "Missing YAML frontmatter.",
            )
        )
        return

    schema_map: dict[str, type[Any]] = {
        "experiences": StrictExperienceFrontmatter,
        "case-studies": StrictCaseStudyFrontmatter,
        "projects": StrictProjectFrontmatter,
        "patents": StrictPatentFrontmatter,
        "publications": StrictPublicationFrontmatter,
    }
    try:
        doc.model = schema_map[doc.folder].model_validate(doc.raw_fm)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ())) or "frontmatter"
            issues.append(
                WikiValidationIssue(
                    severity="error",
                    rule_code="SCHEMA_ERROR",
                    file_path=doc.rel_path,
                    message=f"{loc}: {err.get('msg', 'validation failed')}",
                )
            )
        return

    validate_no_trademark_symbols(doc.rel_path, doc.raw_fm, doc.body, issues)
    if isinstance(doc.model, StrictCaseStudyFrontmatter):
        validate_case_study_body_and_card(doc.rel_path, doc.body, doc.model, issues)
    elif isinstance(doc.model, StrictProjectFrontmatter):
        validate_multi_tenure_project_body(doc.rel_path, doc.body, doc.model, issues)


def _asset_lookup_keys(doc: _ParsedDoc) -> set[str]:
    """Return lowercase lookup keys (file stem and optional frontmatter id/number) for an asset."""
    keys = {doc.stem.lower()}
    if doc.raw_fm:
        for id_key in ("id", "number"):
            val = str(doc.raw_fm.get(id_key) or "").strip().lower()
            if val:
                keys.add(val)
    return keys


def _declared_experience_slugs_for_asset(doc: _ParsedDoc) -> list[str]:
    """Extract authoritative experience slugs declared by an asset's own frontmatter."""
    if isinstance(doc.model, StrictProjectFrontmatter):
        return doc.model.declared_experience_slugs()
    if doc.model is not None and hasattr(doc.model, "related_experience"):
        rel = str(doc.model.related_experience or "").strip()
        return [rel] if rel else []
    if not doc.raw_fm:
        return []
    ordered: list[str] = []
    seen: set[str] = set()
    for key in ("related_experience", "tenure"):
        slug = extract_wikilink_slug(doc.raw_fm.get(key))
        if slug and slug not in seen:
            seen.add(slug)
            ordered.append(slug)
    for slug in extract_wikilink_list(doc.raw_fm.get("tenures")):
        if slug and slug not in seen:
            seen.add(slug)
            ordered.append(slug)
    scopes = doc.raw_fm.get("tenure_scopes")
    if isinstance(scopes, list):
        for entry in scopes:
            if isinstance(entry, dict):
                slug = extract_wikilink_slug(entry.get("experience"))
                if slug and slug not in seen:
                    seen.add(slug)
                    ordered.append(slug)
    return ordered


def _experience_forward_slugs(doc: _ParsedDoc, field: str) -> list[str]:
    """Extract forward wikilink slugs from an experience document for a given field."""
    if isinstance(doc.model, StrictExperienceFrontmatter):
        return list(getattr(doc.model, field))
    if not doc.raw_fm:
        return []
    return extract_wikilink_list(doc.raw_fm.get(field))


def _check_case_study_dates(
    asset_doc: _ParsedDoc,
    fm: StrictCaseStudyFrontmatter,
    exp_by_slug: dict[str, _ParsedDoc],
    issues: list[WikiValidationIssue],
) -> None:
    """Validate declared case-study contribution_dates against referenced experience tenure."""
    exp_doc = exp_by_slug.get(fm.related_experience)
    if not exp_doc or not isinstance(exp_doc.model, StrictExperienceFrontmatter):
        return
    tenure = exp_doc.model.effective_dates()
    if fm.contribution_dates is not None:
        if not span_within_tenure(fm.contribution_dates, tenure):
            issues.append(
                WikiValidationIssue(
                    severity="error",
                    rule_code="CONTRIBUTION_DATE_MISMATCH",
                    file_path=asset_doc.rel_path,
                    message=(
                        f"Declared contribution_dates ({fm.contribution_dates.start}..{fm.contribution_dates.end}) "
                        f"falls outside experience '{exp_doc.stem}' tenure ({tenure.start}..{tenure.end})."
                    ),
                )
            )
    elif not span_within_tenure(fm.dates, tenure):
        issues.append(
            WikiValidationIssue(
                severity="warning",
                rule_code="UNRECORDED_CONTRIBUTION_DATES",
                file_path=asset_doc.rel_path,
                message=(
                    f"Initiative dates ({fm.dates.start}..{fm.dates.end}) extend beyond experience "
                    f"'{exp_doc.stem}' tenure ({tenure.start}..{tenure.end}) while contribution_dates is unrecorded."
                ),
            )
        )


def _check_project_dates(
    asset_doc: _ParsedDoc,
    fm: StrictProjectFrontmatter,
    exp_by_slug: dict[str, _ParsedDoc],
    issues: list[WikiValidationIssue],
) -> None:
    """Validate declared project contribution_dates and tenure_scopes[].contribution_dates."""
    for entry in fm.tenure_scopes:
        exp_doc = exp_by_slug.get(entry.experience)
        if not exp_doc or not isinstance(exp_doc.model, StrictExperienceFrontmatter):
            continue
        if entry.contribution_dates is not None and not span_within_tenure(
            entry.contribution_dates, exp_doc.model.effective_dates()
        ):
            tenure = exp_doc.model.effective_dates()
            issues.append(
                WikiValidationIssue(
                    severity="error",
                    rule_code="CONTRIBUTION_DATE_MISMATCH",
                    file_path=asset_doc.rel_path,
                    message=(
                        f"tenure_scopes entry for '{entry.experience}' contribution_dates "
                        f"({entry.contribution_dates.start}..{entry.contribution_dates.end}) falls outside "
                        f"experience tenure ({tenure.start}..{tenure.end})."
                    ),
                )
            )
    if fm.contribution_dates is not None and fm.related_experience:
        exp_doc = exp_by_slug.get(fm.related_experience)
        if exp_doc and isinstance(exp_doc.model, StrictExperienceFrontmatter):
            tenure = exp_doc.model.effective_dates()
            if not span_within_tenure(fm.contribution_dates, tenure):
                issues.append(
                    WikiValidationIssue(
                        severity="error",
                        rule_code="CONTRIBUTION_DATE_MISMATCH",
                        file_path=asset_doc.rel_path,
                        message=(
                            f"Declared contribution_dates ({fm.contribution_dates.start}..{fm.contribution_dates.end}) "
                            f"falls outside experience '{exp_doc.stem}' tenure ({tenure.start}..{tenure.end})."
                        ),
                    )
                )


def _validate_contribution_dates(
    asset_doc: _ParsedDoc,
    exp_by_slug: dict[str, _ParsedDoc],
    issues: list[WikiValidationIssue],
) -> None:
    """Validate declared contribution_dates against referenced experience tenure."""
    if isinstance(asset_doc.model, StrictCaseStudyFrontmatter):
        _check_case_study_dates(asset_doc, asset_doc.model, exp_by_slug, issues)
    elif isinstance(asset_doc.model, StrictProjectFrontmatter):
        _check_project_dates(asset_doc, asset_doc.model, exp_by_slug, issues)


def _build_asset_indexes(
    assets_by_folder: dict[str, list[_ParsedDoc]],
) -> dict[str, dict[str, _ParsedDoc]]:
    """Index assets per folder by lowercase stem and frontmatter id."""
    indexes: dict[str, dict[str, _ParsedDoc]] = {}
    for folder, docs in assets_by_folder.items():
        mapping: dict[str, _ParsedDoc] = {}
        for doc in docs:
            for key in _asset_lookup_keys(doc):
                mapping[key] = doc
        indexes[folder] = mapping
    return indexes


def _validate_links_for_scope(
    target_exps: list[_ParsedDoc],
    target_assets: list[_ParsedDoc],
    exp_by_slug: dict[str, _ParsedDoc],
    asset_indexes: dict[str, dict[str, _ParsedDoc]],
    issues: list[WikiValidationIssue],
    scoped_role_slug: str | None = None,
) -> None:
    """Check forward links, reverse links, orphan forward links, and unsynced experience indexes."""
    for exp_doc in target_exps:
        for field, folder in ASSET_FOLDERS.items():
            idx = asset_indexes.get(folder, {})
            for ref in _experience_forward_slugs(exp_doc, field):
                resolved = idx.get(ref.lower())
                if resolved is None:
                    issues.append(
                        WikiValidationIssue(
                            severity="error",
                            rule_code="BROKEN_FORWARD_LINK",
                            file_path=exp_doc.rel_path,
                            message=f"Frontmatter '{field}' link '[[{ref}]]' does not resolve in wiki/{folder}/.",
                        )
                    )
                    continue
                if exp_doc.stem not in _declared_experience_slugs_for_asset(resolved):
                    issues.append(
                        WikiValidationIssue(
                            severity="error",
                            rule_code="ORPHAN_FORWARD_LINK",
                            file_path=exp_doc.rel_path,
                            message=(
                                f"Frontmatter '{field}' lists '[[{ref}]]' ({resolved.rel_path}), "
                                f"but that asset does not declare '{exp_doc.stem}' in its authoritative frontmatter."
                            ),
                        )
                    )

    for asset_doc in target_assets:
        field = FOLDER_TO_FIELD[asset_doc.folder]
        asset_keys = _asset_lookup_keys(asset_doc)
        for exp_slug in _declared_experience_slugs_for_asset(asset_doc):
            if scoped_role_slug is not None and exp_slug != scoped_role_slug:
                continue
            target_exp = exp_by_slug.get(exp_slug)
            if target_exp is None:
                issues.append(
                    WikiValidationIssue(
                        severity="error",
                        rule_code="BROKEN_REVERSE_LINK",
                        file_path=asset_doc.rel_path,
                        message=f"Authoritative link to experience '[[{exp_slug}]]' does not exist in wiki/experiences/.",
                    )
                )
                continue
            forward_keys = {slug.lower() for slug in _experience_forward_slugs(target_exp, field)}
            if not (asset_keys & forward_keys):
                issues.append(
                    WikiValidationIssue(
                        severity="error",
                        rule_code="UNSYNCED_EXPERIENCE_INDEX",
                        file_path=target_exp.rel_path,
                        message=(
                            f"Asset '{asset_doc.rel_path}' declares experience '{exp_slug}', "
                            f"but '{target_exp.rel_path}' does not list it under '{field}'."
                        ),
                    )
                )


def _select_role_bundle_docs(
    role_slug: str,
    exp_by_slug: dict[str, _ParsedDoc],
    assets_by_folder: dict[str, list[_ParsedDoc]],
    asset_indexes: dict[str, dict[str, _ParsedDoc]],
) -> tuple[list[_ParsedDoc], list[_ParsedDoc]]:
    """Collect the target experience doc and all forward- or reverse-linked asset docs for one role."""
    role_exp = exp_by_slug[role_slug]
    bundle_assets: dict[str, _ParsedDoc] = {}
    for field, folder in ASSET_FOLDERS.items():
        for ref in _experience_forward_slugs(role_exp, field):
            resolved = asset_indexes[folder].get(ref.lower())
            if resolved is not None:
                bundle_assets[resolved.rel_path] = resolved
    for docs in assets_by_folder.values():
        for asset_doc in docs:
            if role_slug in _declared_experience_slugs_for_asset(asset_doc):
                bundle_assets[asset_doc.rel_path] = asset_doc
    return [role_exp], [bundle_assets[k] for k in sorted(bundle_assets)]


def _run_validation(wiki_dir: Path, role_slug: str | None = None) -> WikiValidationReport:
    """Execute deterministic validation for either the full vault or a single role bundle."""
    safe_wiki = validate_path(wiki_dir)
    issues: list[WikiValidationIssue] = []
    experiences_dir = validate_path(safe_wiki / "wiki" / "experiences")
    if not safe_wiki.exists() or not experiences_dir.exists():
        issues.append(
            WikiValidationIssue(
                severity="error",
                rule_code="MISSING_WIKI_DIR",
                file_path=str(safe_wiki),
                message=f"Wiki directory or wiki/experiences/ folder does not exist or is inaccessible: {safe_wiki}",
            )
        )
        return WikiValidationReport(
            wiki_dir=str(safe_wiki),
            scope="role_bundle" if role_slug is not None else "vault",
            role_slug=role_slug,
            checked_files=0,
            issues=issues,
        )

    exp_docs = _load_folder_docs(safe_wiki, "experiences")
    exp_by_slug = {doc.stem: doc for doc in exp_docs}
    assets_by_folder = {folder: _load_folder_docs(safe_wiki, folder) for folder in ASSET_FOLDERS.values()}
    asset_indexes = _build_asset_indexes(assets_by_folder)

    if role_slug is not None:
        if role_slug not in exp_by_slug:
            issues.append(
                WikiValidationIssue(
                    severity="error",
                    rule_code="MISSING_ROLE_FILE",
                    file_path=f"wiki/experiences/{role_slug}.md",
                    message=f"Target experience file for role '{role_slug}' does not exist.",
                )
            )
            return WikiValidationReport(
                wiki_dir=str(safe_wiki),
                scope="role_bundle",
                role_slug=role_slug,
                checked_files=0,
                issues=issues,
            )
        target_exps, target_assets = _select_role_bundle_docs(role_slug, exp_by_slug, assets_by_folder, asset_indexes)
    else:
        target_exps = exp_docs
        target_assets = [doc for docs in assets_by_folder.values() for doc in docs]

    for doc in [*target_exps, *target_assets]:
        _validate_doc_schema(doc, issues)
    for asset_doc in target_assets:
        _validate_contribution_dates(asset_doc, exp_by_slug, issues)
    _validate_links_for_scope(target_exps, target_assets, exp_by_slug, asset_indexes, issues, role_slug)

    return WikiValidationReport(
        wiki_dir=str(safe_wiki),
        scope="role_bundle" if role_slug is not None else "vault",
        role_slug=role_slug,
        checked_files=len(target_exps) + len(target_assets),
        issues=issues,
    )


def validate_wiki_inputs(wiki_dir: Path) -> WikiValidationReport:
    """Run a whole-vault deterministic structural audit across experiences and linked assets."""
    return _run_validation(wiki_dir, role_slug=None)


def validate_role_bundle_inputs(wiki_dir: Path, role_slug: str) -> WikiValidationReport:
    """Run a strict pre-flight structural gate for a single role bundle."""
    return _run_validation(wiki_dir, role_slug=role_slug)


def format_validation_report(report: WikiValidationReport) -> str:
    """Render a concise human-readable report for CLI output."""
    scope_desc = f"role bundle '{report.role_slug}'" if report.role_slug else "whole vault"
    lines = [f"=== kb-validate ({scope_desc}) — {report.wiki_dir} ==="]
    by_file: dict[str, list[WikiValidationIssue]] = {}
    for issue in report.issues:
        by_file.setdefault(issue.file_path, []).append(issue)
    for file_path in sorted(by_file):
        lines.append(f"- {file_path}")
        for issue in by_file[file_path]:
            prefix = "ERROR" if issue.severity == "error" else "WARN"
            lines.append(f"  [{prefix}] {issue.rule_code}: {issue.message}")
    status = "PASSED" if report.is_valid else "FAILED"
    lines.append(
        f"Summary: {status} | checked_files={report.checked_files} | "
        f"errors={len(report.errors)} | warnings={len(report.warnings)}"
    )
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only pre-flight validator for CareerOS wiki inputs.")
    parser.add_argument("--wiki-dir", default=None, help="Path to the llm-wiki root directory.")
    parser.add_argument("--role", default=None, help="Optional experience slug to validate a single role bundle.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for `uv run kb-validate`."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args()
    if args.wiki_dir:
        set_wiki_dir(args.wiki_dir)
    wiki_dir = get_wiki_dir()
    report = validate_role_bundle_inputs(wiki_dir, args.role) if args.role else validate_wiki_inputs(wiki_dir)
    print(format_validation_report(report))
    if not report.is_valid:
        sys.exit(1)


if __name__ == "__main__":
    main()
