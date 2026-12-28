"""Retrieval functions for wiki candidate information, education, projects, patents, and regional strategy."""

import logging
from pathlib import Path
import re
import sys
from typing import Any
from langchain_core.messages import HumanMessage
from generation.asset_retrieval import (
    _calculate_project_recency_factor as _calculate_project_recency_factor,
    _parse_yaml_frontmatter_from_text as _parse_yaml_frontmatter_from_text,
    extract_linked_asset_slugs as extract_linked_asset_slugs,
    retrieve_and_score_case_studies as retrieve_and_score_case_studies,
    retrieve_and_score_notes as retrieve_and_score_notes,
    retrieve_and_score_patents as retrieve_and_score_patents,
    retrieve_and_score_projects as retrieve_and_score_projects,
    retrieve_and_score_published_works as retrieve_and_score_published_works,
    score_by_keywords as score_by_keywords,
)
from generation.formatting import BRACKET_LINK_PATTERN, invoke_structured_llm, load_prompt, strip_wikilinks
from generation.strategy import (
    discover_available_strategies as discover_available_strategies,
    resolve_regional_strategy as resolve_regional_strategy,
    resolve_track_strategy as resolve_track_strategy,
)
from schemas.cv_models import SkillBridgingOutput
from schemas.wiki_models import ExperienceScope, RoleEvidenceBundle
from utils import extract_wikilink_list, extract_wikilink_slug

logger = logging.getLogger(__name__)


def _resolve_prompt(filename: str) -> str:
    helpers = sys.modules.get("generation.helpers")
    if helpers and hasattr(helpers, "load_prompt"):
        return str(helpers.load_prompt(filename))
    return load_prompt(filename)


def get_subject_info(wiki_dir: Path) -> str:
    """Retrieve subject personal/contact info from wiki/profile.md, falling back to entities."""
    profile_path = wiki_dir / "wiki" / "profile.md"
    if profile_path.exists():
        return profile_path.read_text(encoding="utf-8")

    entities_dir = wiki_dir / "wiki" / "entities"
    if entities_dir.exists():
        for ent in entities_dir.glob("*.md"):
            c = ent.read_text(encoding="utf-8")
            if c.startswith("---"):
                fm = _parse_yaml_frontmatter_from_text(c)
                if fm:
                    category = str(fm.get("category", "")).lower()
                    tags = [str(t).lower() for t in fm.get("tags", []) if t]
                    if category == "person" or "person" in tags:
                        return c
            if any(x in c for x in ['tags: ["person"', 'tags: ["person",', '- "person"', '- person']):
                return c
    return ""


def generate_skill_bridging_map(llm: Any, skills: list[str], keywords: list[str]) -> dict[str, str]:
    """Ask LLM to construct an explicit key-value mapping of required JD skills
    to sibling/equivalent candidate skills."""
    skills_summary = "\n".join(skills)

    system_template = _resolve_prompt("skill_bridging_map.txt")
    prompt = (
        system_template
        .replace("{KEYWORDS}", ", ".join(keywords))
        .replace("{SKILLS_SUMMARY}", skills_summary)
    )
    parsed: SkillBridgingOutput = invoke_structured_llm(
        llm, SkillBridgingOutput, [HumanMessage(content=prompt)]
    )
    return parsed.mappings


def _parse_education_candidate(f: Path) -> dict[str, Any] | None:
    """Parse a single education candidate file."""
    edu_text = f.read_text(encoding="utf-8")
    inst = ""
    start_year = ""
    status = ""
    fm = _parse_yaml_frontmatter_from_text(edu_text)
    if fm:
        inst_raw = str(fm.get("institution", ""))
        inst_match = BRACKET_LINK_PATTERN.search(inst_raw)
        inst = inst_match.group(1) if inst_match else inst_raw.strip().lower()

        dates = fm.get("dates", {})
        if isinstance(dates, dict):
            start_date_val = str(dates.get("start", ""))
            if start_date_val:
                start_year = start_date_val[:4]
        status = str(fm.get("status", ""))

    if not inst:
        inst = f.name.replace(".md", "").split("-")[0]

    return {
        "path": f,
        "content": edu_text,
        "inst": inst,
        "start_year": start_year,
        "status": status,
        "size": len(edu_text)
    }


def retrieve_and_deduplicate_education(wiki_dir: Path) -> list[str]:
    """Retrieve and deduplicate candidate education entries."""
    education_dir = wiki_dir / "wiki" / "education"
    edu_candidates: list[dict[str, Any]] = []
    if not education_dir.exists():
        return []

    for f in education_dir.glob("*.md"):
        cand = _parse_education_candidate(f)
        if cand is not None:
            edu_candidates.append(cand)

    def edu_sort_key(x: dict[str, Any]) -> tuple[int, int]:
        is_completed = 1 if "completed" in str(x["status"]).lower() else 0
        return (is_completed, x["size"])

    edu_candidates.sort(key=edu_sort_key, reverse=True)

    education_content: list[str] = []
    seen_edu: set[tuple[str, str]] = set()
    for item in edu_candidates:
        key = (item["inst"], item["start_year"])
        if key not in seen_edu:
            seen_edu.add(key)
            education_content.append(item["content"])
    return education_content


def retrieve_few_shots(wiki_dir: Path, keywords: list[str]) -> list[str]:
    """Retrieve and score past successful few-shot resume examples from applications/ (or legacy wiki/synthesis/)."""
    candidate_files = [
        f for d in (wiki_dir / "applications", wiki_dir / "wiki" / "synthesis") if d.exists() for f in d.rglob("*.md")
    ]
    scored_examples: list[tuple[int, str, str]] = []
    for f in candidate_files:
        cv_content = f.read_text(encoding="utf-8")
        if re.search(r'status:\s*["\']?(Offer|Technical-Interview)["\']?', cv_content, re.IGNORECASE):
            scored_examples.append((score_by_keywords(cv_content, keywords), f.name, cv_content))

    scored_examples.sort(key=lambda x: x[0], reverse=True)
    few_shot_examples: list[str] = []
    for fs_score, fs_name, fs_content in scored_examples[:1]:
        fs_content_pruned = (
            fs_content[:12000] + "\n\n... [TRUNCATED SUCCESSFUL PAST CV FOR BREVITY] ...\n"
            if len(fs_content) > 12000
            else fs_content
        )
        few_shot_examples.append(
            f"--- SUCCESSFUL PAST CV: {fs_name} (RELEVANCE SCORE: {fs_score}) ---\n"
            f"{fs_content_pruned}\n"
            f"--- END SUCCESSFUL PAST CV ---\n"
        )
    return few_shot_examples


def retrieve_languages(wiki_dir: Path) -> list[str]:
    """Retrieve and format spoken languages from wiki/languages."""
    languages_dir = wiki_dir / "wiki" / "languages"
    if not languages_dir.exists():
        return []

    languages_content = []
    for f in sorted(languages_dir.glob("*.md")):
        content = f.read_text(encoding="utf-8")
        fm = _parse_yaml_frontmatter_from_text(content)
        title = fm.get("title", f.stem.replace("lang-", "").capitalize())
        proficiency = fm.get("proficiency", "")
        cefr = fm.get("cefr", "")

        detail = f" ({cefr})" if cefr else ""
        if proficiency:
            languages_content.append(f"- **{title}**: {proficiency}{detail}")
        else:
            languages_content.append(f"- **{title}**")

    return languages_content


def retrieve_voice_guide(wiki_dir: Path) -> str:
    """Retrieve the candidate's personal voice & style guide from wiki/voice/my-voice.md."""
    candidates = [
        wiki_dir / "wiki" / "voice" / "my-voice.md",
        wiki_dir / "wiki" / "notes" / "my-voice.md",
    ]
    for path in candidates:
        if path.exists():
            return path.read_text(encoding="utf-8").strip()
    return ""


def retrieve_company_entity(wiki_dir: Path, org_slug: str) -> str:
    """Retrieve 1-line company context from wiki/entities/{org_slug}.md if available."""
    if not org_slug:
        return ""
    entity_path = wiki_dir / "wiki" / "entities" / f"{org_slug}.md"
    if not entity_path.exists():
        return ""
    content = entity_path.read_text(encoding="utf-8")
    fm = _parse_yaml_frontmatter_from_text(content)
    summary = str(fm.get("summary") or fm.get("description") or "").strip()
    if summary:
        return summary
    body = re.sub(r"^---\n.*?\n---", "", content, flags=re.DOTALL).strip()
    for line in body.splitlines():
        clean = line.strip()
        if clean and not clean.startswith("#"):
            return strip_wikilinks(clean)[:240]
    return ""


def _read_linked_markdown_bodies(directory: Path, slugs: list[str]) -> list[str]:
    """Read and strip frontmatter from linked markdown files by slug."""
    results: list[str] = []
    if not directory.exists():
        return results
    for slug in slugs:
        clean_slug = extract_wikilink_slug(slug)
        if not clean_slug:
            continue
        file_path = directory / f"{clean_slug}.md"
        if file_path.exists():
            raw = file_path.read_text(encoding="utf-8")
            body = re.sub(r"^---\n.*?\n---", "", raw, flags=re.DOTALL).strip()
            results.append(strip_wikilinks(body or raw))
    return results


def assemble_role_evidence_bundles(wiki_dir: Path, selected_entries: list[str]) -> list[dict[str, Any]]:
    """Assemble Hub-and-Spoke RoleEvidenceBundles linking each role to its company entity and child spokes."""
    bundles: list[dict[str, Any]] = []
    for idx, entry in enumerate(selected_entries):
        name_match = re.search(r"CAREER ENTRY:\s*([^\s|]+)", entry)
        role_slug = name_match.group(1).replace(".md", "") if name_match else f"role-{idx}"
        score_match = re.search(r"SEMANTIC RELEVANCE SCORE:\s*(\d+)", entry)
        rel_score = int(score_match.group(1)) if score_match else 75
        fm = _parse_yaml_frontmatter_from_text(entry)
        org_slug = extract_wikilink_slug(fm.get("organization"))
        raw_scope = fm.get("scope")
        scope_dict: dict[str, Any] = raw_scope if isinstance(raw_scope, dict) else {}
        company_ctx = str(scope_dict.get("company_context", "")).strip() or retrieve_company_entity(wiki_dir, org_slug)

        cs_links = extract_wikilink_list(fm.get("case_studies", []))
        proj_links = extract_wikilink_list(fm.get("projects", []))
        pat_links = extract_wikilink_list(fm.get("patents", []))
        note_links = extract_wikilink_list(fm.get("notes", []))
        raw_dates = fm.get("dates")
        dates: dict[str, Any] = raw_dates if isinstance(raw_dates, dict) else {}
        body_only = re.sub(r"^--- CAREER ENTRY:.*?---\n", "", entry, flags=re.DOTALL)
        body_only = re.sub(r"--- END CAREER ENTRY ---\s*$", "", body_only, flags=re.DOTALL)
        body_only = re.sub(r"^\s*JUSTIFICATION:.*?\n", "", body_only)
        body_only = re.sub(r"^\s*---\n.*?\n---", "", body_only, flags=re.DOTALL).strip()
        bullets = [
            strip_wikilinks(line.strip("- *•\t "))
            for line in body_only.splitlines()
            if line.strip().startswith(("- ", "* ", "• "))
        ]
        scope_obj = ExperienceScope.model_validate({str(k): str(v) for k, v in scope_dict.items() if v is not None})
        bundle = RoleEvidenceBundle(
            slug=role_slug,
            title=str(fm.get("title", role_slug)),
            organization_slug=org_slug,
            organization_name=org_slug.replace("-", " ").title() if org_slug else "Organization",
            organization_overview=company_ctx,
            location=str(fm.get("location", "")),
            start_date=str(dates.get("start", "")),
            end_date=str(dates.get("end", "Present")),
            employment_type=str(fm.get("employment_type", "Permanent")),
            scope=scope_obj,
            achievements=bullets,
            linked_case_studies=_read_linked_markdown_bodies(wiki_dir / "wiki" / "case-studies", cs_links),
            linked_projects=_read_linked_markdown_bodies(wiki_dir / "wiki" / "projects", proj_links),
            linked_patents=_read_linked_markdown_bodies(wiki_dir / "wiki" / "patents", pat_links),
            linked_notes=_read_linked_markdown_bodies(wiki_dir / "wiki" / "notes", note_links),
            skills=[str(s) for s in fm.get("skills", []) if s] if isinstance(fm.get("skills"), list) else [],
            relevance_score=min(100, max(0, rel_score)),
        )
        bundles.append(bundle.model_dump())

    return bundles
