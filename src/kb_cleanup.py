"""
Administrative cleanup script for the Career Operating System's Wiki experiences.
This script performs a retroactive sweep across all experience files to dynamically
partition achievements, semantically deduplicate redundant bullets, and merge frontmatter fields.
"""

import argparse
import logging
import re
import shutil
import sys
from datetime import date
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
import yaml

from kb_config import get_model_for_step, get_wiki_dir, set_wiki_dir
from kb_schema_sync import sync_wiki_schema
from schemas.wiki_models import _normalize_employment_type
from tools.catalog import save_catalog
from tools.sync_case_studies import sync_case_studies
from utils import extract_wikilink_slug, format_wikilink, format_wikilink_list, slugify_path_segment, validate_path

logger = logging.getLogger(__name__)
APPLICATIONS_YAML = "applications.yaml"


def _llm_text(content: str | list[Any]) -> str:
    """Coerce LLM content response into a standard string."""
    return content if isinstance(content, str) else " ".join(str(part) for part in content)


def _strip_outer_markdown_code_block(content: str) -> str:
    """If the content starts with markdown backticks, strips them and returns standard frontmatter/body."""
    if not content.startswith("```"):
        return content

    lines = content.splitlines()
    closing_idx = -1
    for idx in range(1, len(lines)):
        if lines[idx].strip() in ("```", "```markdown", "```yaml"):
            closing_idx = idx
            break

    if closing_idx == -1:
        return content

    fm_lines = lines[1:closing_idx]
    body_lines = lines[closing_idx+1:]
    fm_lines_cleaned = [line for line in fm_lines if line.strip() != "---"]
    fm_content = "\n".join(fm_lines_cleaned)
    body_content = "\n".join(body_lines)
    return f"---\n{fm_content}\n---\n\n{body_content}"


def _clean_frontmatter_lines(fm_lines: list[str]) -> str:
    """Remove comments and backticks from frontmatter lines and strip them."""
    cleaned_fm_lines = []
    for line in fm_lines:
        if line.strip().startswith("```"):
            continue
        cleaned_line = re.sub(r'(?s)<!--.*?-->', '', line).strip()
        cleaned_line = cleaned_line.split('<!--')[0].strip()
        cleaned_fm_lines.append(cleaned_line)
    return "\n".join(cleaned_fm_lines)


def _clean_body_lines(body_lines: list[str]) -> str:
    """Strip leading and trailing backticks or empty lines from body."""
    while body_lines and (body_lines[0].strip() == "```" or not body_lines[0].strip()):
        body_lines.pop(0)
    while body_lines and (body_lines[-1].strip() == "```" or not body_lines[-1].strip()):
        body_lines.pop()
    return "\n".join(body_lines)


def _clean_frontmatter(content: str) -> str:
    """Extract and sanitize the frontmatter block and body formatting."""
    content = _strip_outer_markdown_code_block(content.strip())

    lines = content.splitlines()
    boundary_indices = [i for i, line in enumerate(lines) if line.strip() == "---"]

    if len(boundary_indices) < 2:
        return content

    i, j = boundary_indices[0], boundary_indices[1]
    cleaned_fm = _clean_frontmatter_lines(lines[i+1:j])
    body = _clean_body_lines(lines[j+1:])

    return f"---\n{cleaned_fm}\n---\n\n{body}"


def run_cleanup(wiki_dir: Path, dry_run: bool = False) -> None:
    """
    Run retroactive clean-up sweep on all experience files in the wiki.
    """
    experiences_dir = wiki_dir / "wiki" / "experiences"
    if not experiences_dir.exists():
        print(f"❌ Experiences directory not found at: {experiences_dir}", file=sys.stderr)
        return

    experiences_dir_resolved = experiences_dir.resolve()

    # 1. Create a safe backup before doing anything in-place
    if not dry_run:
        backup_dir = wiki_dir / "wiki" / "experiences_backup"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        shutil.copytree(experiences_dir, backup_dir)
        print(f"📦 Created a safe backup of experience files in: {backup_dir.name}")

    files = sorted(experiences_dir.glob("*.md"))
    print(f"🧹 Found {len(files)} experience file(s) to process")

    llm = get_model_for_step("INGESTION_MERGE")
    today = date.today().isoformat()

    # Load prompts externalized to src/prompts/ingestion/
    prompts_dir = Path(__file__).parent / "prompts" / "ingestion"
    system_template = (prompts_dir / "cleanup_system.txt").read_text(encoding="utf-8")
    user_template = (prompts_dir / "cleanup_user.txt").read_text(encoding="utf-8")

    total_processed = 0
    total_errors = 0

    for f in files:
        # Skip backup directories or temporary files
        if "backup" in str(f.parent):
            continue

        print(f"\n✨ Consolidating and cleaning up: {f.name}")
        content = f.read_text(encoding="utf-8")

        system_prompt = system_template
        prompt = f"TODAY'S DATE: {today}\n\n" + user_template.replace("{content}", content)

        if dry_run:
            print(f"  [DRY RUN] Would rewrite: {f.name}")
            total_processed += 1
            continue

        try:
            response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=prompt)])
            cleaned_content = _clean_frontmatter(_llm_text(response.content))

            # Simple validation: ensure frontmatter dashes exist
            if cleaned_content.count("---") >= 2:
                # Securely construct file path to satisfy static code analysis (prevent path traversal)
                safe_file_path = (experiences_dir_resolved / f.name).resolve()
                if safe_file_path.parent != experiences_dir_resolved:
                    raise ValueError(f"Security Alert: Attempted path traversal via file name: {f.name}")
                validate_path(safe_file_path).write_text(cleaned_content, encoding="utf-8")
                print(f"  ✅ Successfully cleaned and consolidated: {f.name}")
                total_processed += 1
            else:
                raise ValueError("LLM response did not contain valid YAML frontmatter delimiters.")
        except Exception as e:
            print(f"  ❌ Error processing {f.name}: {e}", file=sys.stderr)
            total_errors += 1

    print(f"\n{'=' * 50}")
    print(f"🎉 Cleanup completed. Processed: {total_processed}  Errors: {total_errors}")
    if not dry_run:
        print("ℹ️  All cleaned files have been written directly to wiki/experiences/.")
        print("ℹ️  A backup is available in wiki/experiences_backup/ in case you need to revert any changes.")


def _normalize_single_wikilink_fields(fm: dict[str, Any]) -> tuple[bool, str]:
    """Normalize single-value wikilink fields in frontmatter; return (modified, org_slug)."""
    modified = False
    org_slug = ""
    for single_key in ("organization", "institution", "target_organization", "related_experience", "tenure"):
        val = fm.get(single_key)
        slug = extract_wikilink_slug(val) if val else ""
        if not slug:
            continue
        if single_key == "organization":
            org_slug = slug
        formatted = format_wikilink(slug)
        if val != formatted:
            fm[single_key] = formatted
            modified = True
    return modified, org_slug


def _normalize_list_wikilink_fields(fm: dict[str, Any]) -> bool:
    """Normalize list-value wikilink fields in frontmatter; return True if modified."""
    modified = False
    for list_key in ("related_experiences", "related", "case_studies", "projects", "patents", "notes"):
        val = fm.get(list_key)
        if not val:
            continue
        formatted_list = format_wikilink_list(val)
        if val != formatted_list:
            fm[list_key] = formatted_list
            modified = True
    return modified


def _normalize_frontmatter_dict(fm: dict[str, Any]) -> tuple[bool, str]:
    """Normalize wikilinks and employment_type in a frontmatter dict; return (modified, org_slug)."""
    single_mod, org_slug = _normalize_single_wikilink_fields(fm)
    list_mod = _normalize_list_wikilink_fields(fm)
    emp_mod = False
    if fm.get("employment_type"):
        canonical_emp = _normalize_employment_type(fm["employment_type"])
        if fm["employment_type"] != canonical_emp:
            fm["employment_type"] = canonical_emp
            emp_mod = True
    return (single_mod or list_mod or emp_mod), org_slug


def _normalize_single_file_frontmatter(md_file: Path, dry_run: bool) -> tuple[bool, str]:
    """Normalize YAML frontmatter wikilinks in a single markdown file and return (modified, org_slug)."""
    content = md_file.read_text(encoding="utf-8")
    if not content.startswith("---"):
        return False, ""
    parts = content.split("---", 2)
    try:
        fm = yaml.safe_load(parts[1]) or {} if len(parts) >= 3 else {}
    except Exception:
        return False, ""
    if not isinstance(fm, dict):
        return False, ""

    modified, org_slug = _normalize_frontmatter_dict(fm)
    if modified and not dry_run:
        new_fm = yaml.dump(fm, default_flow_style=False, sort_keys=False, allow_unicode=True).strip()
        body = parts[2].lstrip("\n")
        validate_path(md_file).write_text(f"---\n{new_fm}\n---\n\n{body}", encoding="utf-8")
    return modified, org_slug


def _extract_dossier_meta_from_cv(cv_file: Path, fallback_name: str) -> tuple[str, str, str]:
    """Extract (date_str, company_slug, role_slug) from a synthesis CV frontmatter or folder/file name."""
    date_str, company_raw, role_raw = "", "", ""
    try:
        content = cv_file.read_text(encoding="utf-8")
        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                fm = yaml.safe_load(parts[1]) or {}
                if isinstance(fm, dict):
                    date_str = str(fm.get("created") or fm.get("updated") or "")[:10]
                    company_raw = extract_wikilink_slug(fm.get("target_organization")) or ""
                    role_raw = str(fm.get("target_role") or "")
    except Exception:
        pass

    name_clean = fallback_name.removesuffix(".md").removeprefix("synthesis-cv-")
    date_match = re.search(r"(\d{4}-\d{2}-\d{2})", name_clean)
    if not date_str and date_match:
        date_str = date_match.group(1)
    if not date_str:
        date_str = date.today().isoformat()

    remainder = re.sub(r"^\d{4}-\d{2}-\d{2}-?", "", name_clean)
    remainder = re.sub(r"-?\d{4}-\d{2}-\d{2}$", "", remainder).strip("-_")
    if not company_raw and remainder:
        parts_rem = remainder.split("-", 1)
        company_raw = parts_rem[0]
        if not role_raw and len(parts_rem) > 1:
            role_raw = parts_rem[1]

    company_slug = slugify_path_segment(company_raw, max_len=24, fallback="unknown-company")
    role_slug = slugify_path_segment(role_raw or remainder, max_len=36, fallback="unknown-role")
    return date_str, company_slug, role_slug


def _update_crm_paths(crm_path: Path, path_map: dict[str, str], dry_run: bool) -> None:
    """Rewrite migrated application paths inside applications/applications.yaml."""
    if not path_map or not crm_path.exists() or dry_run:
        return
    try:
        text = crm_path.read_text(encoding="utf-8")
        updated = text
        for old_rel, new_rel in path_map.items():
            updated = updated.replace(old_rel, new_rel)
            updated = updated.replace(old_rel.replace("/", "\\"), new_rel)
        if updated != text:
            validate_path(crm_path).write_text(updated, encoding="utf-8")
    except Exception as e:
        logger.warning("Failed to update CRM paths in %s: %s", crm_path, e)


def migrate_application_dossiers(wiki_dir: Path, dry_run: bool = False) -> dict[str, int]:
    """Reorganize flat legacy applications/ dossiers and loose synthesis-cv-*.md files into applications/{company}/{date}-{role}/cv.md."""
    vault_root = wiki_dir.parent if wiki_dir.name == "wiki" else wiki_dir
    apps_dir = vault_root / "applications"
    stats = {"dossiers_migrated": 0, "files_migrated": 0}
    if not apps_dir.is_dir():
        return stats

    path_map: dict[str, str] = {}
    for entry in sorted(apps_dir.iterdir()):
        if entry.is_dir() and re.match(r"^\d{4}-\d{2}-\d{2}-", entry.name):
            synth_files = list(entry.glob("synthesis-cv-*.md"))
            primary_cv = synth_files[0] if synth_files else (entry / "cv.md" if (entry / "cv.md").exists() else entry / "Tailored_CV.md")
            if not primary_cv.exists():
                continue
            date_str, comp_slug, role_slug = _extract_dossier_meta_from_cv(primary_cv, entry.name)
            target_dir = apps_dir / comp_slug / f"{date_str}-{role_slug}"
            stats["dossiers_migrated"] += 1
            old_rel = f"applications/{entry.name}/{primary_cv.name}"
            new_rel = f"applications/{comp_slug}/{date_str}-{role_slug}/cv.md"
            path_map[old_rel] = new_rel
            if dry_run:
                print(f"  [DRY RUN] Would migrate dossier: {entry.name} -> {comp_slug}/{date_str}-{role_slug}/cv.md")
            else:
                target_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(primary_cv), str(target_dir / "cv.md"))
                for extra in list(entry.iterdir()):
                    if extra.name == "Tailored_CV.md" and (target_dir / "cv.md").exists():
                        extra.unlink()
                    elif extra.is_file() and not (target_dir / extra.name).exists():
                        shutil.move(str(extra), str(target_dir / extra.name))
                shutil.rmtree(entry, ignore_errors=True)
        elif entry.is_file() and entry.name.startswith("synthesis-cv-") and entry.suffix == ".md":
            date_str, comp_slug, role_slug = _extract_dossier_meta_from_cv(entry, entry.name)
            target_dir = apps_dir / comp_slug / f"{date_str}-{role_slug}"
            stats["files_migrated"] += 1
            path_map[f"wiki/synthesis/{entry.name}"] = f"applications/{comp_slug}/{date_str}-{role_slug}/cv.md"
            path_map[f"applications/{entry.name}"] = f"applications/{comp_slug}/{date_str}-{role_slug}/cv.md"
            if dry_run:
                print(f"  [DRY RUN] Would migrate file: {entry.name} -> {comp_slug}/{date_str}-{role_slug}/cv.md")
            else:
                target_dir.mkdir(parents=True, exist_ok=True)
                if not (target_dir / "cv.md").exists():
                    shutil.move(str(entry), str(target_dir / "cv.md"))

    _update_crm_paths(apps_dir / APPLICATIONS_YAML, path_map, dry_run=dry_run)
    return stats


def _migrate_legacy_wiki_files(wiki_root: Path, vault_root: Path) -> None:
    """Move legacy log, catalog, CRM, and synthesis files out of wiki_root into vault_root."""
    if wiki_root == vault_root:
        return
    for name, overwrite in (("log.md", False), ("catalog.json", True)):
        src, dst = wiki_root / name, vault_root / name
        if src.exists() and (overwrite or not dst.exists()):
            shutil.move(str(src), str(dst))
    apps_dir = vault_root / "applications"
    legacy_crm = wiki_root / APPLICATIONS_YAML
    if legacy_crm.exists():
        apps_dir.mkdir(parents=True, exist_ok=True)
        if not (apps_dir / APPLICATIONS_YAML).exists():
            shutil.move(str(legacy_crm), str(apps_dir / APPLICATIONS_YAML))
    legacy_synth = wiki_root / "synthesis"
    if legacy_synth.is_dir():
        apps_dir.mkdir(parents=True, exist_ok=True)
        for synth_file in legacy_synth.glob("*.md"):
            target_synth = apps_dir / synth_file.name
            if not target_synth.exists():
                shutil.move(str(synth_file), str(target_synth))


def _create_missing_company_entities(
    entities_dir: Path, org_to_experiences: dict[str, list[str]], dry_run: bool
) -> int:
    """Create missing company entity markdown files for referenced organizations."""
    if not dry_run:
        entities_dir.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    created = 0
    for org_slug, exp_stems in sorted(org_to_experiences.items()):
        entity_file = entities_dir / f"{org_slug}.md"
        if entity_file.exists():
            continue
        created += 1
        if dry_run:
            continue
        title = org_slug.replace("-", " ").title()
        fm_yaml = yaml.dump(
            {
                "type": "entity",
                "entity_type": "company",
                "title": title,
                "summary": f"{title} — organization referenced in candidate career history.",
                "experiences": [format_wikilink(s) for s in exp_stems],
                "created": today,
                "updated": today,
                "tags": ["company", "employer"],
                "sources": ["kb-cleanup"],
            },
            default_flow_style=False,
            sort_keys=False,
        ).strip()
        validate_path(entity_file).write_text(f"---\n{fm_yaml}\n---\n\n# {title}\n\nCompany entity record.\n", encoding="utf-8")
    return created


def normalize_wiki_frontmatter(wiki_dir: Path, dry_run: bool = False) -> dict[str, int]:
    """Repair unquoted [[slug]] YAML nested lists across the wiki, migrate legacy root/app files, and create company entities."""
    vault_root = wiki_dir.parent if wiki_dir.name == "wiki" else wiki_dir
    wiki_root = vault_root / "wiki" if (vault_root / "wiki").is_dir() else vault_root
    stats = {"files_scanned": 0, "files_updated": 0, "entities_created": 0}
    org_to_experiences: dict[str, list[str]] = {}

    if not dry_run:
        _migrate_legacy_wiki_files(wiki_root, vault_root)

    for md_file in sorted(wiki_root.rglob("*.md")):
        if "backup" in str(md_file):
            continue
        stats["files_scanned"] += 1
        updated, org_slug = _normalize_single_file_frontmatter(md_file, dry_run=dry_run)
        if updated:
            stats["files_updated"] += 1
        if org_slug and md_file.parent.name == "experiences":
            org_to_experiences.setdefault(org_slug, []).append(md_file.stem)

    stats["entities_created"] = _create_missing_company_entities(wiki_root / "entities", org_to_experiences, dry_run=dry_run)
    stats.update(migrate_application_dossiers(vault_root, dry_run=dry_run))
    return stats


def extract_voice_profile(wiki_dir: Path, dry_run: bool = False) -> Path:
    """Synthesize or refresh wiki/voice/my-voice.md from cover letters and first-person notes."""
    wiki_root = wiki_dir / "wiki" if (wiki_dir / "wiki").is_dir() else wiki_dir
    voice_path = validate_path(wiki_root / "voice" / "my-voice.md")
    samples: list[str] = []
    for subdir in ["cover-letters", "notes"]:
        folder = wiki_root / subdir
        if not folder.is_dir():
            continue
        for md_file in sorted(folder.glob("*.md"))[:5]:
            raw = md_file.read_text(encoding="utf-8")
            body = re.sub(r"^---\n.*?\n---", "", raw, flags=re.DOTALL).strip()
            if body:
                samples.append(f"### Sample ({md_file.name})\n{body[:600]}")

    today = date.today().isoformat()
    sample_section = "\n\n".join(samples) if samples else "No cover letters or notes ingested yet."
    content = (
        f"---\ntype: voice\ntitle: \"Candidate Personal Voice & Style Guide\"\n"
        f"english_proficiency: \"Fluent Professional\"\npreferred_tone: \"Direct, evidence-led, pragmatic\"\n"
        f"created: {today}\nupdated: {today}\ntags: [\"voice\", \"style-guide\"]\nsources: [\"kb-cleanup\"]\n---\n\n"
        f"# My Voice & Writing Style Guide\n\n"
        f"## 1. Core Voice & Cadence\n"
        f"- Prefer concrete architectural nouns and verifiable metrics over generic AI adjectives.\n"
        f"- Keep bullet sentences direct (18-24 words).\n\n"
        f"## 2. Forbidden AI Clichés\n"
        f"- Never use: spearheaded, synergized, visionary, testament to, dynamic fast-paced environment.\n\n"
        f"## 3. Extracted Writing Samples\n{sample_section}\n"
    )
    if not dry_run:
        voice_path.parent.mkdir(parents=True, exist_ok=True)
        voice_path.write_text(content, encoding="utf-8")
    return voice_path


def main() -> None:
    """CLI entry point for the experiences cleanup and migration tool."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    parser = argparse.ArgumentParser(description="Career OS Wiki Maintenance & Cleanup Tool (safe by default; pass an explicit action flag)")
    parser.add_argument("--wiki-dir", help="Path to llm-wiki folder (defaults to PATHS.WIKI_DIR in config.yaml)")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without modifying files")
    parser.add_argument("--sync-schema", action="store_true", help="[Zero-LLM] Sync schema.md & strategy frontmatter")
    parser.add_argument("--normalize-frontmatter", action="store_true", help="[Zero-LLM] Normalize YAML frontmatter & entities")
    parser.add_argument("--migrate-applications", action="store_true", help="[Zero-LLM] Migrate flat applications/ to nested layout")
    parser.add_argument("--sync-case-studies", action="store_true", help="[Zero-LLM] Link case studies into parent experiences")
    parser.add_argument("--generate-catalog", action="store_true", help="[Zero-LLM] Rebuild catalog.json index")
    parser.add_argument("--extract-voice", action="store_true", help="[Zero-LLM] Refresh wiki/voice/my-voice.md")
    parser.add_argument("--consolidate-experiences", action="store_true", help="[LLM] Rewrite & deduplicate experience bullets via LLM")
    args = parser.parse_args()
    if args.wiki_dir:
        set_wiki_dir(args.wiki_dir)
    wiki_dir = get_wiki_dir()
    actions: list[tuple[bool, Any]] = [
        (args.sync_schema, lambda: print(f"✨ Wiki schema & strategy sync complete: {sync_wiki_schema(wiki_dir, dry_run=args.dry_run)}")),
        (args.migrate_applications, lambda: print(f"✨ Application dossier migration complete: {migrate_application_dossiers(wiki_dir, dry_run=args.dry_run)}")),
        (args.normalize_frontmatter, lambda: print(f"✨ Frontmatter normalization complete: {normalize_wiki_frontmatter(wiki_dir, dry_run=args.dry_run)}")),
        (args.extract_voice, lambda: print(f"✨ Voice profile updated at: {extract_voice_profile(wiki_dir, dry_run=args.dry_run)}")),
        (args.generate_catalog, lambda: print(f"✨ Catalog generated at: {save_catalog(wiki_dir)}")),
        (args.sync_case_studies, lambda: print(f"✨ Case study synchronization complete: {sync_case_studies(wiki_dir, dry_run=args.dry_run)}")),
        (args.consolidate_experiences, lambda: run_cleanup(wiki_dir, dry_run=args.dry_run)),
    ]
    for enabled, handler in actions:
        if enabled:
            handler()
            return
    parser.print_help()


if __name__ == "__main__":
    # Add current directory and src/ to path to allow importing config correctly
    sys.path.insert(0, str(Path(__file__).parent))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()
