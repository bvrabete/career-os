"""Small shared helpers used by generation graph nodes."""

from pathlib import Path
import re
from typing import Any

import kb_config
from generation.evidence_mapping import parse_experience_entry_to_dict
from generation.formatting import strip_wikilinks
from schemas.evidence_models import ExperienceRecord
from generation.grouping import (
    _detect_employment_type,
    _extract_start_date_normalized,
    _get_org_slug,
    _is_parallel_startup_track,
    resolve_timeline_conflicts,
)
from generation.pruning import (
    _deduplicate_scored_experiences,
    _get_wiki_dir,
    calculate_experience_weight,
)
from generation.retrieval import (
    _parse_yaml_frontmatter_from_text,
    retrieve_and_deduplicate_education,
)
from generation.state import CVPipelineState
from schemas.cv_models import (
    CompressionDecision,
    CompressionPlanOutput,
    CVRoleEntry,
    EducationItem,
    LanguageItem,
    StructuredCVDocument,
)


def resolve_max_pages(state: CVPipelineState) -> int:
    """Resolve target pages from typed strategy metadata or its human-readable description."""
    strategy_meta = state.get("strategy_metadata")
    if strategy_meta and hasattr(strategy_meta, "max_pages"):
        return int(strategy_meta.max_pages)

    strategy_text = state.get("strategy_info", "").lower()
    if "3 pages" in strategy_text or "3-page" in strategy_text:
        return 3
    if "1 page" in strategy_text or "1-page" in strategy_text:
        return 1
    return 2


def _load_and_resolve_experience_files(
    wiki_dir: Path | None = None,
    org_culture: str = "corporate",
    parallel_venture_policy: str = "strict_single_timeline",
) -> list[tuple[int, str, str, str]]:
    """Load canonical experience files from disk and resolve deduplication/timeline conflicts."""
    base_dir = wiki_dir if wiki_dir is not None else _get_wiki_dir()
    experiences_dir = base_dir / "wiki" / "experiences"
    if not experiences_dir.exists():
        return []

    loaded: list[tuple[int, str, str, str]] = []
    for entry_path in sorted(experiences_dir.glob("*.md")):
        content = entry_path.read_text(encoding="utf-8")
        if len(content) < 50:
            continue
        loaded.append((50, entry_path.name, content, "Raw canonical wiki record"))

    def _calc_weight(item: tuple[int, str, str, str]) -> float:
        s, _, c, _ = item
        item_fm = _parse_yaml_frontmatter_from_text(c)
        emp_t = _detect_employment_type(item_fm, c)
        return calculate_experience_weight(s, item_fm, employment_type=emp_t, org_culture=org_culture)

    loaded.sort(key=_calc_weight, reverse=True)
    deduplicated = _deduplicate_scored_experiences(loaded)
    scoring_cfg = kb_config.get_scoring_config()
    min_contract_score = int(scoring_cfg.get("MIN_CONCURRENT_CONTRACT_SCORE", 25))
    effective_policy = "highlight_entrepreneurial" if org_culture == "startup" else parallel_venture_policy
    deduplicated = resolve_timeline_conflicts(
        deduplicated,
        parallel_venture_policy=effective_policy,
        min_contract_score=min_contract_score,
    )
    deduplicated.sort(
        key=lambda item: _extract_start_date_normalized(_parse_yaml_frontmatter_from_text(item[2])),
        reverse=True,
    )
    return deduplicated


def _coerce_linked_slugs(raw_val: Any) -> list[str]:
    """Extract normalized wikilink slugs from a YAML list or scalar."""
    items = raw_val if isinstance(raw_val, list) else ([raw_val] if raw_val else [])
    return [str(x).strip().strip("[]").strip() for x in items if str(x).strip()]


def retrieve_typed_experiences(
    wiki_dir: Path | None = None,
    org_culture: str = "corporate",
    parallel_venture_policy: str = "strict_single_timeline",
) -> tuple[list[ExperienceRecord], list[str]]:
    """Load canonical experience files directly into typed ExperienceRecord models at the disk boundary."""
    deduplicated = _load_and_resolve_experience_files(wiki_dir, org_culture, parallel_venture_policy)
    records: list[ExperienceRecord] = []
    slugs: list[str] = []
    for _, name, content, _ in deduplicated:
        slug = name.removesuffix(".md")
        slugs.append(slug)
        clean_content = re.sub(r"<!--.*?-->", "", content, flags=re.DOTALL).strip()
        fm = _parse_yaml_frontmatter_from_text(clean_content)
        org_slug = _get_org_slug(name, fm)
        if org_slug and org_slug not in slugs:
            slugs.append(org_slug)
        parsed = parse_experience_entry_to_dict(clean_content)
        records.append(
            ExperienceRecord(
                slug=slug,
                title=str(parsed.get("title") or slug),
                organization=str(parsed.get("organization") or ""),
                location=str(parsed.get("location") or ""),
                dates_display=str(parsed.get("dates_display") or ""),
                employment_type=str(parsed.get("employment_type") or "Permanent"),
                score=float(parsed.get("score") or 0.7),
                achievements=list(parsed.get("achievements") or []),
                sources=list(parsed.get("source_files") or []),
                source_ref=f"wiki/experiences/{slug}",
                linked_case_studies=_coerce_linked_slugs(fm.get("case_studies")),
                linked_projects=_coerce_linked_slugs(fm.get("projects")),
                linked_published_works=(
                    _coerce_linked_slugs(fm.get("publications")) + _coerce_linked_slugs(fm.get("patents"))
                ),
            )
        )
    return records, slugs


def retrieve_raw_experiences(
    wiki_dir: Path | None = None,
    org_culture: str = "corporate",
    parallel_venture_policy: str = "strict_single_timeline",
) -> tuple[list[str], list[str]]:
    """Load all canonical experience entries with timeline resolution and zero bullet-dropping or LLM compression."""
    deduplicated = _load_and_resolve_experience_files(wiki_dir, org_culture, parallel_venture_policy)
    if not deduplicated:
        return [], []

    entries: list[str] = []
    slugs: list[str] = []
    for _, name, content, justification in deduplicated:
        slug = name.replace(".md", "")
        slugs.append(slug)
        fm = _parse_yaml_frontmatter_from_text(content)
        emp_type = _detect_employment_type(fm, content)
        is_startup = _is_parallel_startup_track(fm)
        start_date_str = _extract_start_date_normalized(fm)
        org_slug = _get_org_slug(name, fm)
        if org_slug and org_slug not in slugs:
            slugs.append(org_slug)
        clean_content = re.sub(r"<!--.*?-->", "", content, flags=re.DOTALL).strip()
        wrapped = (
            f"--- CAREER ENTRY: {name} | START_DATE: {start_date_str} | "
            f"EMPLOYMENT_TYPE: {emp_type} | IS_STARTUP_TRACK: {is_startup} | "
            f"(SEMANTIC RELEVANCE SCORE: 50) ---\n"
            f"JUSTIFICATION: {justification}\n"
            f"{clean_content}\n"
            f"--- END CAREER ENTRY ---\n"
        )
        entries.append(wrapped)

    return entries, slugs


def _humanize_institution(raw_inst: Any) -> str:
    """Strip wikilinks and convert kebab-case institution slugs into readable titles."""
    text = str(raw_inst or "").strip()
    if not text:
        return ""
    if "[[" in text:
        cleaned = strip_wikilinks(text)
        return cleaned.replace("-", " ").title() if "-" in cleaned and " " not in cleaned else cleaned
    return text


def retrieve_typed_education(wiki_dir: Path) -> list[EducationItem]:
    """Retrieve and deduplicate canonical education entries as typed EducationItem models."""
    raw_entries = retrieve_and_deduplicate_education(wiki_dir)
    items: list[EducationItem] = []
    for entry in raw_entries:
        fm = _parse_yaml_frontmatter_from_text(entry)
        degree = str(fm.get("title") or fm.get("degree") or "").strip()
        if not degree:
            continue
        institution = _humanize_institution(fm.get("institution"))
        location = str(fm.get("location") or "").strip()
        dates = fm.get("dates")
        end_raw = (
            str(dates.get("end") or dates.get("start") or "")
            if isinstance(dates, dict)
            else str(fm.get("year") or "")
        )
        year = end_raw.strip()[:4] if end_raw.strip() else ""
        items.append(EducationItem(degree=degree, institution=institution, location=location, year=year))
    return items


def retrieve_typed_languages(wiki_dir: Path) -> list[LanguageItem]:
    """Retrieve spoken languages from wiki/languages as typed LanguageItem models."""
    languages_dir = wiki_dir / "wiki" / "languages"
    if not languages_dir.exists():
        return []
    items: list[LanguageItem] = []
    for f in sorted(languages_dir.glob("*.md")):
        content = f.read_text(encoding="utf-8")
        fm = _parse_yaml_frontmatter_from_text(content)
        title = str(fm.get("title") or f.stem.replace("lang-", "").capitalize()).strip()
        proficiency = str(fm.get("proficiency") or "").strip()
        cefr = str(fm.get("cefr") or "").strip()
        if title:
            items.append(LanguageItem(language=title, proficiency=proficiency, cefr=cefr))
    return items


def _compress_role_list(
    roles: list[CVRoleEntry],
    omitted_by_id: dict[str, str],
    rewrites_by_id: dict[str, str],
    manifest: list[CompressionDecision],
) -> list[CVRoleEntry]:
    """Apply omissions and rewrites to a list of roles and append exact CompressionDecisions."""
    updated_roles: list[CVRoleEntry] = []
    for role in roles:
        new_bullets: list[str] = []
        new_ids: list[list[str]] = []
        remaining_count = len(role.bullets)
        for idx, bullet in enumerate(role.bullets):
            ev_ids = role.bullet_evidence_ids[idx] if idx < len(role.bullet_evidence_ids) else []
            primary_id = ev_ids[0] if ev_ids else ""
            if primary_id and primary_id in omitted_by_id and remaining_count > 1:
                remaining_count -= 1
                manifest.append(
                    CompressionDecision(
                        action="omitted",
                        original_claims=[bullet],
                        resulting_claim="",
                        evidence_ids=ev_ids,
                        reason=omitted_by_id[primary_id],
                    )
                )
                continue
            new_text = rewrites_by_id.get(primary_id, bullet).strip() or bullet
            reason = "Shortened to fit page budget." if new_text != bullet else "Retained within budget."
            manifest.append(
                CompressionDecision(
                    action="retained",
                    original_claims=[bullet],
                    resulting_claim=new_text,
                    evidence_ids=ev_ids,
                    reason=reason,
                )
            )
            new_bullets.append(new_text)
            new_ids.append(ev_ids)
        if new_bullets:
            updated_roles.append(role.model_copy(update={"bullets": new_bullets, "bullet_evidence_ids": new_ids}))
    return updated_roles


def apply_compression_plan(
    before_doc: StructuredCVDocument,
    plan: CompressionPlanOutput,
) -> StructuredCVDocument:
    """Deterministically apply a CompressionPlanOutput to before_doc and build an exact compression_manifest."""
    omitted_by_id = {item.evidence_id: item.reason or "Omitted for page budget." for item in plan.omissions if item.evidence_id}
    rewrites_by_id = {item.evidence_id: item.text for item in plan.rewrites if item.evidence_id and item.text.strip()}
    manifest: list[CompressionDecision] = []
    exp_roles = _compress_role_list(before_doc.experience_roles, omitted_by_id, rewrites_by_id, manifest)
    early_roles = _compress_role_list(before_doc.earlier_career_roles, omitted_by_id, rewrites_by_id, manifest)
    summary = plan.professional_summary.strip() or before_doc.professional_summary
    return before_doc.model_copy(
        update={
            "professional_summary": summary,
            "experience_roles": exp_roles,
            "earlier_career_roles": early_roles,
            "compression_manifest": manifest,
        }
    )
