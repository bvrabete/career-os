"""Case studies generator module for the ingestion pipeline."""

import logging
from pathlib import Path
from typing import Any, Callable
import yaml

from ingestion.helpers import clean_frontmatter, get_wiki_root, load_prompt, slugify
from schemas.wiki_input_models import (
    VALID_CANDIDATE_ATTRIBUTIONS,
    VALID_DELIVERY_STATUSES,
)


def _normalize_delivery_status(cs: dict[str, Any]) -> tuple[str, str | None]:
    """Return canonical delivery_status and status_notes without inventing certainty."""
    raw = str(cs.get("delivery_status") or "").strip().lower()
    notes_raw = cs.get("status_notes")
    notes = str(notes_raw).strip() if notes_raw is not None and str(notes_raw).strip() else None
    if raw in VALID_DELIVERY_STATUSES:
        if raw in ("mixed", "unknown") and not notes:
            notes = "Requires source-backed review during kb-validate migration."
        return raw, notes
    return "unknown", notes or "Delivery status was not explicitly established during automated extraction."


def _normalize_candidate_attribution(cs: dict[str, Any]) -> tuple[str, str | None]:
    """Return canonical candidate_attribution and attribution_notes without inventing ownership."""
    raw = str(cs.get("candidate_attribution") or "").strip().lower()
    notes_raw = cs.get("attribution_notes")
    notes = str(notes_raw).strip() if notes_raw is not None and str(notes_raw).strip() else None
    if raw in VALID_CANDIDATE_ATTRIBUTIONS:
        if raw == "unknown" and not notes:
            notes = "Candidate attribution requires source-backed review."
        return raw, notes
    return "unknown", notes or "Candidate attribution was not explicitly established during automated extraction."


def generate_case_studies(
    llm: Any,
    case_studies: list[dict[str, Any]],
    resolved: dict[str, str],
    today_str: str,
    wiki_outputs: list[dict[str, Any]],
    source_file: str = "",
    load_prompt_fn: Callable[[str], str] = load_prompt,
    get_wiki_root_fn: Callable[[], Any] = get_wiki_root,
) -> None:
    """Generate schema-aligned case study markdown files and append them to wiki_outputs."""
    for cs in case_studies:
        title = cs.get("title", "").strip() or "Case Study"
        raw_org = cs.get("related_raw_org", "")
        org_slug = resolved.get(raw_org, slugify(raw_org))
        title_slug = slugify(title)

        slug = title_slug if org_slug and title_slug.startswith(org_slug) else f"{org_slug}-{title_slug}"
        filename = f"{slug}.md"
        output_path = (get_wiki_root_fn() / "case-studies" / filename).as_posix()

        raw_text = cs.get("raw_text", "")
        body = raw_text
        if raw_text.startswith("---"):
            parts = raw_text.split("---", 2)
            if len(parts) >= 3:
                body = parts[2].strip()

        rel_exp = cs.get("related_experience") or cs.get("tenure") or (f"[[{org_slug}]]" if org_slug else "")
        if rel_exp and not str(rel_exp).startswith("[["):
            rel_exp = f"[[{rel_exp}]]"

        delivery_status, status_notes = _normalize_delivery_status(cs)
        candidate_attribution, attribution_notes = _normalize_candidate_attribution(cs)
        dates = cs.get("dates") if isinstance(cs.get("dates"), dict) else {"start": today_str, "end": today_str}

        fm_data: dict[str, Any] = {
            "type": "case_study",
            "title": title,
            "organization": f"[[{org_slug}]]" if org_slug else "",
            "related_experience": rel_exp,
            "dates": dates,
            "contribution_dates": cs.get("contribution_dates"),
            "delivery_status": delivery_status,
            "status_notes": status_notes,
            "candidate_attribution": candidate_attribution,
            "attribution_notes": attribution_notes,
            "skills": cs.get("skills", []),
            "tags": cs.get("tags", ["architecture"]),
            "created": today_str,
            "updated": today_str,
            "sources": [Path(source_file).name] if source_file else ["ingestion"],
        }
        fm_yaml = yaml.dump(fm_data, default_flow_style=False, sort_keys=False).strip()
        full_content = clean_frontmatter(f"---\n{fm_yaml}\n---\n\n{body}\n")

        wiki_outputs.append(
            {
                "path": output_path,
                "content": full_content,
                "org_slug": org_slug,
                "title": title,
                "validation_errors": [],
            }
        )
        logging.info(f"Generated case study: {filename}")
