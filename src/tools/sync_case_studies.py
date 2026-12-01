"""
Tool to synchronize deep-dive case studies into parent company experience records.
Ensures every file in wiki/case-studies/ has a corresponding STAR achievement one-liner
indexed inside its parent experience file ending with an in-line wikilink:
([[case-studies/{slug}]])
"""

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Any
import yaml

from kb_config import get_wiki_dir
from utils import validate_path, safe_read_text, safe_write_text

logger = logging.getLogger(__name__)


def _extract_frontmatter_and_body(content: str) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter and separate body text; fail fast on undelimited YAML headers."""
    stripped = content.lstrip()
    if not stripped.startswith("---"):
        if re.match(r"^(?:type|title|organization|tenure)\s*:", stripped):
            raise ValueError(
                "Malformed YAML frontmatter: file starts with YAML key(s) but is missing opening/closing '---' delimiters."
            )
        return {}, content

    parts = stripped.split("---", 2)
    if len(parts) < 3:
        raise ValueError("Malformed YAML frontmatter: missing closing '---' delimiter.")

    fm = yaml.safe_load(parts[1]) or {}
    if not isinstance(fm, dict):
        raise ValueError("Malformed YAML frontmatter: expected a YAML mapping.")
    return fm, parts[2].strip()


def _clean_slug(raw_ref: Any) -> str:
    """Extract clean slug from string, list, or wikilink [[slug]]."""
    if not raw_ref:
        return ""
    if isinstance(raw_ref, (list, tuple)):
        if len(raw_ref) > 0:
            return _clean_slug(raw_ref[0])
        return ""
    val = str(raw_ref).strip().strip("'\"")
    m = re.search(r'\[*\[([^\]]+)\]\]*', val)
    if m:
        val = m.group(1).strip().strip("'\"")
    return val


def _extract_case_study_summary(fm: dict[str, Any], body: str, slug: str) -> tuple[str, str]:
    """Extract (title, factual_summary) from a case study without fabricating generic claims."""
    title = str(fm.get("title") or slug.replace("-", " ").title()).strip()

    heading_patterns = (
        r"##\s*Quantified Impact & Results\s*\n+([^#\n]+)",
        r"##\s*(?:Architecture & Technical Implementation|Architecture & System Design|System Architecture)\s*\n+([^#\n]+)",
        r"##\s*(?:\d+\.\s*)?(?:High-Level System Overview|Overview|Executive Summary)\s*\n+([^#\n]+)",
    )
    for pat in heading_patterns:
        match = re.search(pat, body, re.IGNORECASE)
        if match:
            raw_line = match.group(1).strip().lstrip("-* \t")
            if raw_line:
                return title, raw_line

    return title, ""


def _extract_case_study_bullet(fm: dict[str, Any], body: str, slug: str) -> str:
    """Construct a factual achievement bullet ending with a case-study wikilink."""
    title, summary = _extract_case_study_summary(fm, body, slug)
    if summary:
        return f"- **{title}**: {summary} ([[case-studies/{slug}]])"
    return f"- **{title}** ([[case-studies/{slug}]])"


def _format_case_study_reference_line(fm: dict[str, Any], body: str, slug: str) -> str:
    """Format a canonical '## Key Case Studies Referenced' index bullet."""
    title, summary = _extract_case_study_summary(fm, body, slug)
    desc = summary or title
    return f"- [[case-studies/{slug}]] - {desc}"


def _extract_related_slugs(raw_related: Any) -> list[str]:
    """Recursively extract and clean slugs from related frontmatter."""
    slugs: list[str] = []
    if isinstance(raw_related, str):
        cleaned = _clean_slug(raw_related)
        if cleaned:
            slugs.append(cleaned)
    elif isinstance(raw_related, (list, tuple)):
        for item in raw_related:
            slugs.extend(_extract_related_slugs(item))
    return slugs


def _find_parent_experience_file(experiences_dir: Path, fm: dict[str, Any], body: str = "") -> Path | None:
    """Locate the target experience file matching related_experience, tenure, organization, or related slugs."""
    # 1. Exact related_experience or tenure slug match
    tenure_slug = _clean_slug(fm.get("related_experience") or fm.get("tenure"))
    if tenure_slug:
        clean_tenure = tenure_slug.replace("experiences/", "").replace("experience/", "")
        direct_path = experiences_dir / f"{clean_tenure}.md"
        if direct_path.exists():
            return direct_path

    # 2. Organization slug match
    org_slug = _clean_slug(fm.get("organization"))
    if org_slug:
        candidates = list(experiences_dir.glob(f"{org_slug}*.md"))
        if candidates:
            candidates.sort(reverse=True)
            return candidates[0]

    # 3. Related slugs match
    for rel_slug in _extract_related_slugs(fm.get("related")):
        candidates = list(experiences_dir.glob(f"{rel_slug}*.md"))
        if candidates:
            candidates.sort(reverse=True)
            return candidates[0]

    # 4. Text title/body heuristic against experience file stems
    title = str(fm.get("title", "")).lower()
    for exp_file in experiences_dir.glob("*.md"):
        company_prefix = exp_file.stem.split("-")[0]
        if len(company_prefix) >= 4 and (company_prefix in title or company_prefix in body.lower()):
            return exp_file

    return None


def _insert_into_section(lines: list[str], heading_pattern: str, line_to_insert: str) -> str | None:
    """Insert line_to_insert at the end of the bullet list under heading_pattern, or return None if absent."""
    target_idx = -1
    for idx, line in enumerate(lines):
        if re.search(heading_pattern, line, re.IGNORECASE):
            target_idx = idx + 1
            break
    if target_idx == -1:
        return None
    while target_idx < len(lines):
        line_stripped = lines[target_idx].strip()
        if not (line_stripped.startswith(("-", "*")) or not line_stripped):
            break
        target_idx += 1
    lines.insert(target_idx, line_to_insert)
    return "\n".join(lines) + "\n"


def _append_bullet_to_content(exp_content: str, bullet: str, case_study_ref_line: str = "") -> str:
    """Inject case study under '## Key Case Studies Referenced' first, then '## Key Achievements'."""
    ref_line = case_study_ref_line or bullet
    inserted_cs = _insert_into_section(exp_content.splitlines(), r"^\s*###?\s*Key Case Studies Referenced", ref_line)
    if inserted_cs is not None:
        return inserted_cs

    inserted_ach = _insert_into_section(exp_content.splitlines(), r"^\s*###?\s*Key Achievements", bullet)
    if inserted_ach is not None:
        return inserted_ach

    return exp_content.rstrip() + f"\n\n## Key Case Studies Referenced\n\n{ref_line}\n"


def sync_case_studies(wiki_dir: Path, dry_run: bool = False) -> dict[str, int]:
    """
    Synchronizes all case studies in wiki/case-studies/ with parent experience files.

    Returns:
        Summary dict containing counts of processed, synced, already_synced, and unmatched.
    """
    case_studies_dir = wiki_dir / "wiki" / "case-studies"
    experiences_dir = wiki_dir / "wiki" / "experiences"

    stats = {"total": 0, "total_case_studies": 0, "synced": 0, "already_synced": 0, "unmatched": 0}

    if not case_studies_dir.exists() or not experiences_dir.exists():
        logger.warning(f"Case studies or experiences directory missing under {wiki_dir}")
        return stats

    case_files = sorted(case_studies_dir.glob("*.md"))
    stats["total"] = len(case_files)
    stats["total_case_studies"] = len(case_files)

    for case_file in case_files:
        slug = case_file.stem
        case_content = safe_read_text(case_file)
        try:
            fm, body = _extract_frontmatter_and_body(case_content)
        except ValueError as exc:
            raise ValueError(f"{case_file.name}: {exc}") from exc

        parent_exp = _find_parent_experience_file(experiences_dir, fm, body=body)
        if not parent_exp:
            logger.warning(f"No matching parent experience found for case study: {case_file.name}")
            stats["unmatched"] += 1
            continue

        exp_content = safe_read_text(parent_exp)
        wikilink_pattern = f"case-studies/{slug}"

        if wikilink_pattern in exp_content:
            stats["already_synced"] += 1
            continue

        bullet = _extract_case_study_bullet(fm, body, slug)
        ref_line = _format_case_study_reference_line(fm, body, slug)
        updated_content = _append_bullet_to_content(exp_content, bullet, case_study_ref_line=ref_line)

        if not dry_run:
            safe_write_text(parent_exp, updated_content)
            logger.info(f"Synced case study '{slug}' into '{parent_exp.name}'")

        stats["synced"] += 1

    return stats


def main() -> None:
    """CLI Entrypoint for case study synchronization."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="CareerOS Case Study to Experience Synchronizer")
    parser.add_argument("--wiki-dir", help="Path to llm-wiki directory (defaults to PATHS.WIKI_DIR in config.yaml)")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing")
    args = parser.parse_args()

    wiki_dir = validate_path(Path(args.wiki_dir).resolve()) if args.wiki_dir else get_wiki_dir()

    print(f"🔍 Scanning case studies in: {wiki_dir / 'wiki' / 'case-studies'}")
    stats = sync_case_studies(wiki_dir, dry_run=args.dry_run)
    print("✨ Synchronization Summary:")
    print(f"   Total Case Studies : {stats['total']}")
    print(f"   Newly Synced       : {stats['synced']}")
    print(f"   Already Synced     : {stats['already_synced']}")
    print(f"   Unmatched          : {stats['unmatched']}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
