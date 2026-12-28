"""Asset retrieval and scoring helpers for projects, published works, notes, and case studies."""

import datetime
from hashlib import sha256
from pathlib import Path
import re
from typing import Any
import yaml

from generation.star_cleaning import _strip_case_study_tail, _strip_status_tag_prefix
from generation.state import EvidenceItem
from schemas.evidence_models import AssetRecord, CaseStudyRecord


def score_by_keywords(text: str, keywords: list[str]) -> int:
    """Calculate simple keyword overlap score (case-insensitive count of whole word matches)."""
    if not text or not keywords:
        return 0
    score = 0
    text_lower = text.lower()
    for kw in keywords:
        kw_lower = kw.lower().strip()
        if not kw_lower:
            continue
        pattern = r"\b" + re.escape(kw_lower) + r"\b"
        score += len(re.findall(pattern, text_lower))
    return score


def _parse_yaml_frontmatter_from_text(content: str) -> dict[str, Any]:
    """Extract and parse YAML frontmatter mapping from raw or wrapped markdown content."""
    for fm_match in re.finditer(r"(?:^|\n)---\n(.*?)\n---(?:\n|$)", content, re.DOTALL):
        try:
            parsed = yaml.safe_load(fm_match.group(1))
            if isinstance(parsed, dict):
                return parsed
            raise ValueError("YAML frontmatter must be a mapping.")
        except yaml.YAMLError as exc:
            raise ValueError("Invalid YAML frontmatter.") from exc
    return {}


def extract_linked_asset_slugs(selected_entries: list[str], field: str) -> set[str]:
    """Extract normalized wikilink slugs/IDs from a frontmatter list field across selected experiences."""
    slugs: set[str] = set()
    for entry in selected_entries:
        fm = _parse_yaml_frontmatter_from_text(entry)
        raw_val = fm.get(field)
        items = raw_val if isinstance(raw_val, list) else ([raw_val] if raw_val else [])
        for item in items:
            cleaned = str(item).strip().strip("[]").strip().lower()
            if cleaned:
                slugs.add(cleaned)
    return slugs


def _matches_linked_slug(file_path: Path, fm: dict[str, Any], linked_slugs: set[str]) -> bool:
    """Return True if a wiki asset matches any linked slug by stem or frontmatter id."""
    if not linked_slugs:
        return False
    if file_path.stem.lower() in linked_slugs:
        return True
    asset_id = str(fm.get("id") or "").strip().lower()
    return bool(asset_id and asset_id in linked_slugs)


def _score_published_work_file(
    file_path: Path,
    label: str,
    keywords: list[str],
    retrieved_exp_slugs: list[str],
    linked_slugs: set[str],
) -> tuple[bool, int, str, str, str] | None:
    """Score a single patent or publication file; returns None if excluded."""
    content = file_path.read_text(encoding="utf-8")
    fm = _parse_yaml_frontmatter_from_text(content)
    if fm.get("cv_exclude") is True:
        return None
    score = score_by_keywords(content, keywords)
    for slug in retrieved_exp_slugs:
        if f"[[{slug}]]" in content or f": '{slug}'" in content or f": {slug}" in content:
            score += 5
    is_linked = _matches_linked_slug(file_path, fm, linked_slugs)
    if is_linked:
        score += 8
    return (is_linked, score, label, file_path.name, content)


def _calculate_project_recency_factor(fm: dict[str, Any]) -> float:
    """Calculate recency factor (0.1 to 1.0) decaying linearly over 15 years from project dates."""
    dates = fm.get("dates", {})
    if not isinstance(dates, dict):
        return 0.5
    end_val = str(dates.get("end", "")).strip().lower()
    start_val = str(dates.get("start", "")).strip()
    current_year = datetime.date.today().year

    target_year = None
    if end_val in ["present", "current", "ongoing"]:
        target_year = current_year
    elif len(end_val) >= 4 and end_val[:4].isdigit():
        target_year = int(end_val[:4])
    elif len(start_val) >= 4 and start_val[:4].isdigit():
        target_year = int(start_val[:4])

    if target_year is None:
        return 0.5

    years_since = max(0, current_year - target_year)
    return max(0.1, 1.0 - (years_since / 15.0))


def retrieve_and_score_projects(
    wiki_dir: Path,
    keywords: list[str],
    retrieved_exp_slugs: list[str],
    linked_slugs: set[str] | None = None,
) -> list[str]:
    """Retrieve and score candidate projects by relevance, links, and age decay."""
    projects_dir = wiki_dir / "wiki" / "projects"
    scored_projects: list[tuple[float, str, str]] = []
    if not projects_dir.exists():
        return []
    normalized_links = linked_slugs or set()

    for f in projects_dir.glob("*.md"):
        p_content = f.read_text(encoding="utf-8")
        fm = _parse_yaml_frontmatter_from_text(p_content)
        if fm.get("cv_exclude") is True:
            continue
        base_score = float(score_by_keywords(p_content, keywords))
        for slug in retrieved_exp_slugs:
            if f"[[{slug}]]" in p_content or f": '{slug}'" in p_content or f": {slug}" in p_content:
                base_score += 5.0
        if _matches_linked_slug(f, fm, normalized_links):
            base_score += 8.0
        if fm.get("project_nature") in ["open_source", "side_project", "research_prototype"]:
            base_score += 2.0

        recency_factor = _calculate_project_recency_factor(fm)
        final_score = round(base_score * recency_factor, 2)
        scored_projects.append((final_score, f.name, p_content))

    scored_projects.sort(key=lambda x: x[0], reverse=True)
    projects_entries: list[str] = []
    for p_score, p_name, p_content in scored_projects[:3]:
        projects_entries.append(
            f"--- PROJECT ENTRY: {p_name} (RELEVANCE SCORE: {p_score}) ---\n"
            f"{p_content}\n"
            f"--- END PROJECT ENTRY ---\n"
        )
    return projects_entries


def retrieve_and_score_published_works(
    wiki_dir: Path,
    keywords: list[str],
    retrieved_exp_slugs: list[str],
    linked_slugs: set[str] | None = None,
) -> list[str]:
    """Retrieve and score candidate publications and patents by relevance and experience links."""
    normalized_links = linked_slugs or set()
    scored_works: list[tuple[bool, int, str, str, str]] = []
    sources = [
        (wiki_dir / "wiki" / "patents", "PATENT ENTRY"),
        (wiki_dir / "wiki" / "publications", "PUBLICATION ENTRY"),
    ]
    for folder, label in sources:
        if not folder.exists():
            continue
        for f in folder.glob("*.md"):
            scored = _score_published_work_file(f, label, keywords, retrieved_exp_slugs, normalized_links)
            if scored is not None:
                scored_works.append(scored)

    scored_works.sort(key=lambda x: (x[0], x[1]), reverse=True)
    limit = max(6, sum(1 for item in scored_works if item[0]))
    entries: list[str] = []
    for _, work_score, label, work_name, work_content in scored_works[:limit]:
        entries.append(
            f"--- {label}: {work_name} (KEYWORD RELEVANCE SCORE: {work_score}) ---\n"
            f"{work_content}\n"
            f"--- END {label} ---\n"
        )
    return entries


def retrieve_and_score_patents(
    wiki_dir: Path, keywords: list[str], retrieved_exp_slugs: list[str]
) -> list[str]:
    """Deprecated alias for retrieve_and_score_published_works."""
    return retrieve_and_score_published_works(wiki_dir, keywords, retrieved_exp_slugs)


def retrieve_and_score_notes(
    wiki_dir: Path, keywords: list[str], retrieved_exp_slugs: list[str]
) -> list[str]:
    """Retrieve and score performance notes."""
    notes_dir = wiki_dir / "wiki" / "notes"
    scored_notes: list[tuple[int, str, str]] = []
    if not notes_dir.exists():
        return []

    for f in notes_dir.glob("*.md"):
        note_content = f.read_text(encoding="utf-8")
        has_review_tag = "performance-review" in note_content.lower()
        has_relation = any(f"[[{slug}]]" in note_content for slug in retrieved_exp_slugs)

        if has_review_tag or has_relation:
            score = score_by_keywords(note_content, keywords)
            if has_review_tag:
                score += 5
            scored_notes.append((score, f.name, note_content))

    scored_notes.sort(key=lambda x: x[0], reverse=True)
    notes_entries: list[str] = []
    for n_score, n_name, n_content in scored_notes[:5]:
        notes_entries.append(
            f"--- NOTE ENTRY: {n_name} (RELEVANCE SCORE: {n_score}) ---\n"
            f"{n_content}\n"
            f"--- END NOTE ENTRY ---\n"
        )
    return notes_entries


def _strip_frontmatter_block(content: str) -> str:
    """Return markdown body without leading YAML frontmatter."""
    return re.sub(r"^---\n.*?\n---\s*", "", content, count=1, flags=re.DOTALL).strip()


def _coerce_str_list(raw: Any) -> list[str]:
    """Normalize a YAML list or scalar into a list of stripped non-empty strings."""
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if raw:
        return [str(raw).strip()]
    return []


def _extract_h2_sections(body: str) -> dict[str, str]:
    """Split markdown body into lowercase H2 heading -> section text."""
    sections: dict[str, str] = {}
    current_key = "_preamble"
    buf: list[str] = []
    for line in body.splitlines():
        if line.startswith("## "):
            sections[current_key] = "\n".join(buf).strip()
            current_key = line[3:].strip().lower()
            buf = []
        else:
            buf.append(line)
    sections[current_key] = "\n".join(buf).strip()
    return sections


def _extract_section_points(section_text: str) -> list[str]:
    """Extract clean bullet/paragraph points from a case-study markdown section."""
    points: list[str] = []
    for line in section_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith(("- ", "* ", "• ")):
            cleaned = re.sub(r"^\s*(?:[-•]+|\*+\s+)\s*", "", stripped).strip()
            if len(cleaned) >= 15:
                points.append(cleaned)
    if not points and len(section_text.strip()) >= 15:
        points.append(section_text.strip())
    return points


def _pick_section(sections: dict[str, str], prefixes: tuple[str, ...]) -> str:
    """Return concatenated text for all H2 sections matching any prefix."""
    matched = [text for heading, text in sections.items() if any(p in heading for p in prefixes) and text]
    return "\n\n".join(matched).strip()


def retrieve_typed_case_studies(
    wiki_dir: Path,
    keywords: list[str],
    retrieved_exp_slugs: list[str],
    linked_slugs: set[str] | None = None,
) -> list[CaseStudyRecord]:
    """Retrieve ALL case studies linked to selected experiences without premature truncation."""
    cs_dir = wiki_dir / "wiki" / "case-studies"
    if not cs_dir.exists():
        return []
    normalized_links = linked_slugs or set()
    exp_set = {s.lower() for s in retrieved_exp_slugs}
    records: list[CaseStudyRecord] = []

    for f in sorted(cs_dir.glob("*.md")):
        cs_content = f.read_text(encoding="utf-8")
        fm = _parse_yaml_frontmatter_from_text(cs_content)
        if fm.get("cv_exclude") is True:
            continue
        rel_exp = str(fm.get("related_experience") or "").strip().strip("[]").strip()
        is_linked = _matches_linked_slug(f, fm, normalized_links) or (rel_exp.lower() in exp_set)
        has_exp_ref = any(f"[[{slug}]]" in cs_content for slug in retrieved_exp_slugs)
        kw_score = score_by_keywords(cs_content, keywords)
        if not (is_linked or has_exp_ref or kw_score > 0):
            continue
        body = _strip_frontmatter_block(cs_content)
        sections = _extract_h2_sections(body)
        impact_txt = _pick_section(sections, ("quantified impact", "impact", "results", "outcomes"))
        arch_txt = _pick_section(sections, ("architecture", "technical implementation", "implementation", "solution"))
        ctx_txt = _pick_section(sections, ("context", "problem", "overview"))
        attr_txt = _pick_section(sections, ("attribution",))
        records.append(
            CaseStudyRecord(
                slug=f.stem,
                title=str(fm.get("title") or f.stem),
                related_experience=rel_exp,
                sources=_coerce_str_list(fm.get("sources")),
                source_ref=f"wiki/case-studies/{f.name}",
                context_summary=ctx_txt or body[:800],
                architecture_points=_extract_section_points(arch_txt),
                impact_points=_extract_section_points(impact_txt),
                attribution_notes=attr_txt,
                keyword_score=kw_score + (8 if is_linked else 0) + (5 if has_exp_ref else 0),
            )
        )

    records.sort(key=lambda r: r.keyword_score, reverse=True)
    return records


def extract_case_study_evidence_items(case_studies_raw: list[dict[str, Any]] | None) -> list[EvidenceItem]:
    """Atomize typed CaseStudyRecord dicts (or legacy summary dicts) into EvidenceItem records."""
    if not case_studies_raw:
        return []
    items: list[EvidenceItem] = []
    for record in case_studies_raw:
        title = str(record.get("title") or record.get("name") or "Case Study")
        slug = str(record.get("slug") or title)
        parent_slug = str(record.get("related_experience") or "").strip().strip("[]").strip()
        sources = _coerce_str_list(record.get("sources"))
        base_ref = str(record.get("source_ref") or f"wiki/case-studies/{slug}.md")
        raw_points = list(record.get("impact_points") or []) + list(record.get("architecture_points") or [])
        if not raw_points:
            fallback = str(record.get("context_summary") or record.get("summary") or record.get("description") or "").strip()
            raw_points = [fallback] if len(fallback) >= 10 else []
        for idx, pt in enumerate(raw_points, start=1):
            text = _strip_status_tag_prefix(_strip_case_study_tail(str(pt).strip()))
            text = re.sub(
                r"\s*\(`?\[(?:Delivered|In Progress|Planned|WIP|Ongoing|Draft)[^\]]*\]`?\)",
                "",
                text,
                flags=re.IGNORECASE,
            ).strip()
            if len(text) < 10:
                continue
            ev_id = "ev_" + sha256(f"case_study::{title}::{text}".encode("utf-8")).hexdigest()[:20]
            items.append(
                EvidenceItem(
                    id=ev_id,
                    source_ref=f"{base_ref}#point-{idx}",
                    source_files=sources,
                    source_type="case_study",
                    parent_role_slug=parent_slug,
                    role_or_project=title,
                    text=text,
                    existing_role_score=float(record.get("score") or 0.7),
                    impact_assessment=0.75,
                    estimated_words=len(text.split()),
                )
            )
    return items


def retrieve_typed_assets(
    wiki_dir: Path,
    folder_name: str,
    asset_type: str,
    keywords: list[str],
    retrieved_exp_slugs: list[str],
    linked_slugs: set[str] | None = None,
    limit: int = 6,
) -> list[AssetRecord]:
    """Retrieve typed non-role assets (projects, patents, publications, notes)."""
    folder = wiki_dir / "wiki" / folder_name
    if not folder.exists():
        return []
    normalized_links = linked_slugs or set()
    scored: list[tuple[bool, float, AssetRecord]] = []
    for f in sorted(folder.glob("*.md")):
        content = f.read_text(encoding="utf-8")
        fm = _parse_yaml_frontmatter_from_text(content)
        if fm.get("cv_exclude") is True:
            continue
        score = float(score_by_keywords(content, keywords))
        for slug in retrieved_exp_slugs:
            if f"[[{slug}]]" in content or f": '{slug}'" in content or f": {slug}" in content:
                score += 5.0
        is_linked = _matches_linked_slug(f, fm, normalized_links)
        if is_linked:
            score += 8.0
        rel_exp = str(fm.get("related_experience") or fm.get("tenure") or "").strip().strip("[]").strip()
        sources = _coerce_str_list(fm.get("sources")) or _coerce_str_list(fm.get("link") or fm.get("url"))
        record = AssetRecord(
            slug=f.stem,
            asset_type=asset_type,  # type: ignore[arg-type]
            title=str(fm.get("title") or f.stem),
            body=_strip_frontmatter_block(content),
            sources=sources,
            source_ref=f"wiki/{folder_name}/{f.name}",
            related_experience=rel_exp,
            score=score,
        )
        scored.append((is_linked, score, record))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    effective_limit = max(limit, sum(1 for item in scored if item[0]))
    return [item[2] for item in scored[:effective_limit]]


def retrieve_and_score_case_studies(
    wiki_dir: Path,
    keywords: list[str],
    retrieved_exp_slugs: list[str],
    linked_slugs: set[str] | None = None,
) -> list[str]:
    """Retrieve and score candidate case studies by relevance and experience links."""
    case_studies_dir = wiki_dir / "wiki" / "case-studies"
    scored_case_studies: list[tuple[int, str, str]] = []
    if not case_studies_dir.exists():
        return []
    normalized_links = linked_slugs or set()

    for f in case_studies_dir.glob("*.md"):
        cs_content = f.read_text(encoding="utf-8")
        fm = _parse_yaml_frontmatter_from_text(cs_content)
        score = score_by_keywords(cs_content, keywords)
        for slug in retrieved_exp_slugs:
            if f"[[{slug}]]" in cs_content:
                score += 5
        if _matches_linked_slug(f, fm, normalized_links):
            score += 8
        scored_case_studies.append((score, f.name, cs_content))

    scored_case_studies.sort(key=lambda x: x[0], reverse=True)
    case_studies_entries: list[str] = []
    for cs_score, cs_name, cs_content in scored_case_studies[:4]:
        pruned_content = cs_content if len(cs_content) <= 3500 else cs_content[:3500] + "\n... [TRUNCATED CASE STUDY] ..."
        case_studies_entries.append(
            f"--- CASE STUDY ENTRY: {cs_name} (RELEVANCE SCORE: {cs_score}) ---\n"
            f"{pruned_content}\n"
            f"--- END CASE STUDY ENTRY ---\n"
        )
    return case_studies_entries
