"""Non-destructive, idempotent vault schema & strategy frontmatter synchronizer for llm-wiki."""

import logging
from pathlib import Path
from typing import Any

import yaml

from utils import sanitize_ats_ascii, validate_path

logger = logging.getLogger(__name__)

_ASCII_BODY_MAP: dict[str, str] = {
    "\u2192": "->",
    "\u2014": "-",
    "\u2013": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00a0": " ",
}


def _normalize_ascii_text(text: str) -> str:
    """Replace common Unicode arrows, dashes, and curly quotes with 7-bit ASCII equivalents."""
    cleaned = text
    for src_ch, dst_str in _ASCII_BODY_MAP.items():
        if src_ch in cleaned:
            cleaned = cleaned.replace(src_ch, dst_str)
    return sanitize_ats_ascii(cleaned)


def _split_frontmatter(raw_text: str) -> tuple[dict[str, Any] | None, str]:
    """Split a Markdown file into (frontmatter_dict, body_text)."""
    lines = raw_text.splitlines()
    if len(lines) < 3 or lines[0].strip() != "---":
        return None, raw_text
    closing_idx = -1
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            closing_idx = idx
            break
    if closing_idx == -1:
        return None, raw_text
    fm_raw = "\n".join(lines[1:closing_idx])
    loaded = yaml.safe_load(fm_raw)
    fm_dict = loaded if isinstance(loaded, dict) else {}
    body = "\n".join(lines[closing_idx + 1:]).lstrip("\n")
    return fm_dict, body


def _merge_strategy_frontmatter(
    existing_fm: dict[str, Any],
    template_fm: dict[str, Any] | None,
    subdir: str,
) -> dict[str, Any]:
    """Upgrade legacy strategy frontmatter keys without clobbering custom user values."""
    merged = dict(existing_fm)
    if subdir == "locations":
        if merged.get("type") == "strategy":
            merged["type"] = "strategy-location"
        if "region" in merged and "regions" not in merged:
            merged["regions"] = merged.pop("region")
        if template_fm:
            for key in ("regions", "aliases", "is_fallback", "earlier_career_policy"):
                if key not in merged and key in template_fm:
                    merged[key] = template_fm[key]
    elif subdir == "tracks":
        if merged.get("type") == "strategy":
            merged["type"] = "strategy-track"
        if template_fm:
            for key in ("career_stream", "career_levels"):
                if key not in merged and key in template_fm:
                    merged[key] = template_fm[key]
    return merged


def _render_frontmatter_and_body(fm: dict[str, Any], body: str) -> str:
    """Serialize YAML frontmatter and Markdown body cleanly."""
    fm_yaml = yaml.safe_dump(fm, sort_keys=False, allow_unicode=False).strip()
    clean_body = _normalize_ascii_text(body).strip()
    return f"---\n{fm_yaml}\n---\n\n{clean_body}\n"


def _sync_strategy_subdir(
    wiki_dir: Path,
    template_dir: Path,
    subdir: str,
    dry_run: bool,
) -> tuple[int, int]:
    """Sync all strategy markdown files in wiki/strategies/<subdir>/."""
    target_dir = wiki_dir / "wiki" / "strategies" / subdir
    if not target_dir.exists():
        return 0, 0

    template_subdir = template_dir / "wiki" / "strategies" / subdir
    updated_count = 0
    unchanged_count = 0

    for md_file in sorted(target_dir.glob("*.md")):
        safe_file = validate_path(md_file)
        original = safe_file.read_text(encoding="utf-8")
        fm, body = _split_frontmatter(original)
        if fm is None:
            new_text = _normalize_ascii_text(original)
        else:
            tmpl_fm: dict[str, Any] | None = None
            tmpl_file = template_subdir / md_file.name
            if tmpl_file.exists():
                tmpl_fm, _ = _split_frontmatter(tmpl_file.read_text(encoding="utf-8"))
            merged_fm = _merge_strategy_frontmatter(fm, tmpl_fm, subdir)
            new_text = _render_frontmatter_and_body(merged_fm, body)

        if new_text != original:
            if not dry_run:
                safe_file.write_text(new_text, encoding="utf-8")
            updated_count += 1
        else:
            unchanged_count += 1

    return updated_count, unchanged_count


def sync_wiki_schema(
    wiki_dir: Path,
    template_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """
    Idempotently synchronize an existing llm-wiki vault's schema.md and strategy frontmatter
    (locations + tracks) with llm-wiki.template while preserving all custom user prose.
    """
    resolved_wiki = wiki_dir.resolve()
    resolved_template = (
        template_dir.resolve()
        if template_dir is not None
        else (Path(__file__).resolve().parent.parent / "llm-wiki.template").resolve()
    )

    stats = {"schema_updated": 0, "strategies_updated": 0, "strategies_unchanged": 0, "errors": 0}
    tmpl_schema = resolved_template / "schema.md"
    if tmpl_schema.exists():
        target_schema = validate_path(resolved_wiki / "schema.md")
        tmpl_content = tmpl_schema.read_text(encoding="utf-8")
        current_content = target_schema.read_text(encoding="utf-8") if target_schema.exists() else ""
        if current_content != tmpl_content:
            if not dry_run:
                target_schema.parent.mkdir(parents=True, exist_ok=True)
                target_schema.write_text(tmpl_content, encoding="utf-8")
            stats["schema_updated"] = 1

    for subdir in ("locations", "tracks"):
        upd, unch = _sync_strategy_subdir(resolved_wiki, resolved_template, subdir, dry_run=dry_run)
        stats["strategies_updated"] += upd
        stats["strategies_unchanged"] += unch

    return stats
