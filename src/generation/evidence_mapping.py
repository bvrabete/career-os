"""Candidate evidence normalization and requirement support mapping for CV generation."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import re
from typing import Any

from langchain_core.messages import HumanMessage

from generation.formatting import invoke_structured_llm
from generation.helpers import _parse_yaml_frontmatter_from_text, load_prompt, strip_wikilinks
from generation.star_cleaning import coalesce_star_achievements
from generation.state import EvidenceItem, JobRequirement, RequirementSupport
from kb_config import get_model_for_step
from schemas.cv_models import RequirementMapperOutput, RoleEvidenceMappingOutput
from schemas.wiki_models import _normalize_employment_type


def _strip_narrative_reflections(body: str) -> str:
    """Remove Tier-2 Narrative & Reflections section so reflective prose is not treated as factual bullets."""
    start_match = re.search(r"^##[ \t]+Narrative[ \t]*&[ \t]*Reflections\b", body, flags=re.MULTILINE)
    if not start_match:
        return body
    next_heading = re.search(r"^##[ \t]+", body[start_match.end() :], flags=re.MULTILINE)
    end_idx = start_match.end() + next_heading.start() if next_heading else len(body)
    return (body[: start_match.start()] + body[end_idx:]).strip()


def _extract_dates_display(fm: dict[str, Any]) -> str:
    """Extract display date range from nested dates dict or top-level start/end fields."""
    dates_raw = fm.get("dates")
    if isinstance(dates_raw, dict):
        start_s = str(dates_raw.get("start") or "").strip()
        end_s = str(dates_raw.get("end") or "Present").strip()
        return f"{start_s} - {end_s}" if start_s else ""
    start_s = str(fm.get("start") or "").strip()
    end_s = str(fm.get("end") or "Present").strip()
    return f"{start_s} - {end_s}" if start_s else ""


def parse_experience_entry_to_dict(entry_str: str) -> dict[str, Any]:
    """Parse a wrapped or raw experience markdown string into a normalized dict with atomic achievement bullets."""
    fm = _parse_yaml_frontmatter_from_text(entry_str)
    title = str(fm.get("title") or "").strip()
    if not title:
        name_match = re.search(r"CAREER ENTRY:\s*([^\s|]+)", entry_str)
        title = name_match.group(1).replace(".md", "") if name_match else "Experience"

    score_match = re.search(r"SEMANTIC RELEVANCE SCORE:\s*(\d+)", entry_str)
    score = float(score_match.group(1)) / 100.0 if score_match else 0.7

    body = re.sub(r"^--- CAREER ENTRY:.*?---\n", "", entry_str, flags=re.DOTALL)
    body = re.sub(r"--- END CAREER ENTRY ---\s*$", "", body, flags=re.DOTALL)
    body = re.sub(r"^\s*JUSTIFICATION:.*?\n", "", body)
    body = re.sub(r"^\s*---\n.*?\n---", "", body, flags=re.DOTALL).strip()
    body = _strip_narrative_reflections(body)

    bullets: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith(("- ", "* ", "• ")):
            raw_bullet = re.sub(r"^\s*[-*•]+\s*", "", stripped).strip()
            if re.match(r"^(?:\[\[)?case-studies/", raw_bullet, re.IGNORECASE):
                continue
            cleaned = strip_wikilinks(raw_bullet)
            if len(cleaned) >= 10:
                bullets.append(cleaned)

    if not bullets and len(body) >= 10:
        for para in body.split("\n\n"):
            clean_p = strip_wikilinks(para.strip())
            if len(clean_p) >= 10 and not clean_p.startswith("#") and not clean_p.startswith("JUSTIFICATION:"):
                bullets.append(clean_p)

    org_raw = str(fm.get("organization") or "").strip()
    org_clean = strip_wikilinks(org_raw).replace("-", " ").title() if org_raw.startswith("[[") else org_raw
    dates_display = _extract_dates_display(fm)

    return {
        "title": title,
        "source_ref": _extract_experience_source_ref(entry_str),
        "source_files": _coerce_source_files(fm.get("sources")),
        "organization": org_clean,
        "location": str(fm.get("location") or "").strip(),
        "dates_display": dates_display,
        "employment_type": _normalize_employment_type(fm.get("employment_type")),
        "score": min(1.0, max(0.1, score)),
        "achievements": bullets or [strip_wikilinks(entry_str.strip())],
    }


def build_role_catalog(entries: list[str]) -> dict[str, dict[str, str]]:
    """Index canonical role metadata by source page slug."""
    catalog: dict[str, dict[str, str]] = {}
    for entry in entries:
        parsed = parse_experience_entry_to_dict(entry)
        slug = str(parsed.get("source_ref") or "")
        if slug:
            catalog[slug] = {
                key: str(parsed.get(key) or "")
                for key in ("title", "organization", "location", "dates_display", "employment_type")
            }
    return catalog


def _extract_experience_source_ref(entry: str) -> str:
    """Return the canonical wiki page slug from a retrieved career entry wrapper."""
    match = re.search(r"CAREER ENTRY:\s*([^\s|]+)", entry)
    if match:
        return match.group(1).removesuffix(".md")
    fm = _parse_yaml_frontmatter_from_text(entry)
    return str(fm.get("id") or fm.get("slug") or "experience")


def _coerce_source_files(raw_sources: Any) -> list[str]:
    """Normalize page-level source paths without inventing claim-level locations."""
    if isinstance(raw_sources, str):
        return [raw_sources] if raw_sources.strip() else []
    if isinstance(raw_sources, list):
        return [str(item).strip() for item in raw_sources if str(item).strip()]
    return []


def parse_asset_entry_to_dict(entry: str, asset_type: str) -> dict[str, Any]:
    """Extract a retrieved wiki asset's stable page reference and source-file list."""
    fm = _parse_yaml_frontmatter_from_text(entry)
    folder = {"case_study": "case-studies"}.get(asset_type, f"{asset_type}s")
    marker = re.search(r"ENTRY:\s*([^\s|]+)", entry)
    page_name = marker.group(1) if marker else str(fm.get("id") or fm.get("title") or asset_type)
    body = re.sub(r"^--- [A-Z ]+ ENTRY:.*?---\n", "", entry, flags=re.DOTALL)
    body = re.sub(r"--- END [A-Z ]+ ENTRY ---\s*$", "", body, flags=re.DOTALL)
    body = re.sub(r"^---\n.*?\n---\s*", "", body, flags=re.DOTALL).strip()
    sources = _coerce_source_files(fm.get("sources"))
    if not sources:
        fallback_ref = fm.get("link") or fm.get("url") or fm.get("repo")
        sources = _coerce_source_files(fallback_ref)
    return {
        "title": str(fm.get("title") or page_name.removesuffix(".md")),
        "description": body,
        "summary": body,
        "abstract": body,
        "text": body,
        "source_ref": f"wiki/{folder}/{page_name}",
        "sources": sources,
    }


def extract_requirements_from_jd(jd: str, target_persona: str = "") -> list[JobRequirement]:
    """Extract explicit, typed, weighted requirement records from a target job description."""
    if not jd or not jd.strip():
        return []

    try:
        llm = get_model_for_step("REQUIREMENT_MAPPING", format="json")
        prompt_tmpl = load_prompt("requirement_mapper.txt")
        prompt = prompt_tmpl.replace("{JOB_DESCRIPTION}", jd).replace("{TARGET_PERSONA}", target_persona)
        parsed_reqs: RequirementMapperOutput = invoke_structured_llm(
            llm, RequirementMapperOutput, [HumanMessage(content=prompt)]
        )
        reqs_raw = parsed_reqs.requirements

        requirements: list[JobRequirement] = []
        for index, r in enumerate(reqs_raw, start=1):
            text = r.text.strip()
            if not text:
                continue
            requirements.append(
                JobRequirement(
                    id=r.id or f"req-{index}",
                    text=text,
                    category=r.category,
                    priority=r.priority,
                    weight=r.weight,
                    keywords=r.keywords,
                    source_text=r.source_text,
                )
            )
        if requirements:
            return requirements
        raise ValueError("Requirement mapping returned no requirements for a nonempty job description")
    except Exception as e:
        raise RuntimeError("Requirement mapping failed") from e


def extract_candidate_evidence_items(
    experiences_raw: list[dict[str, Any]] | None = None,
    projects_raw: list[dict[str, Any]] | None = None,
    patents_raw: list[dict[str, Any]] | None = None,
    case_studies_raw: list[dict[str, Any]] | None = None,
    notes_raw: list[dict[str, Any]] | None = None,
) -> list[EvidenceItem]:
    """Normalize retrieved candidate assets into atomic EvidenceItem records."""
    evidence_items: list[EvidenceItem] = []

    if experiences_raw:
        for exp_idx, exp in enumerate(experiences_raw):
            role_title = str(exp.get("title") or exp.get("role") or exp.get("organization") or "Experience")
            role_score = float(exp.get("score") or exp.get("final_score") or 0.5)
            achievements = exp.get("achievements") or exp.get("bullets") or []
            if isinstance(achievements, str):
                achievements = [a.strip() for a in achievements.split("\n") if a.strip()]

            for b_idx, bullet_str in enumerate(coalesce_star_achievements(achievements)):
                if len(bullet_str) < 10:
                    continue
                role_source = str(exp.get("source_ref") or exp.get("title") or "experience")
                item_id = _stable_evidence_id("experience", role_source, bullet_str)
                impact = _assess_impact_metrics(bullet_str)
                words = len(bullet_str.split())
                evidence_items.append(
                    EvidenceItem(
                        id=item_id,
                        source_ref=f"wiki/experiences/{role_source}#achievement-{b_idx + 1}",
                        source_files=[str(source) for source in exp.get("source_files", [])],
                        source_type="experience",
                        role_or_project=role_title,
                        text=bullet_str,
                        existing_role_score=role_score,
                        impact_assessment=impact,
                        estimated_words=words,
                    )
                )

    if projects_raw:
        for p_idx, proj in enumerate(projects_raw):
            title = str(proj.get("title") or proj.get("name") or "Project")
            desc = str(proj.get("description") or proj.get("summary") or "").strip()
            score = float(proj.get("score") or 0.5)
            if len(desc) >= 10:
                evidence_items.append(
                    EvidenceItem(
                        id=_stable_evidence_id("project", title, desc),
                        source_ref=str(proj.get("source_ref") or f"project:{title}#description"),
                        source_files=_coerce_source_files(proj.get("sources")),
                        source_type="project",
                        role_or_project=title,
                        text=desc,
                        existing_role_score=score,
                        impact_assessment=_assess_impact_metrics(desc),
                        estimated_words=len(desc.split()),
                    )
                )

    if patents_raw:
        for pat_idx, pat in enumerate(patents_raw):
            title = str(pat.get("title") or "Patent")
            abstract = str(pat.get("abstract") or pat.get("summary") or "").strip()
            score = float(pat.get("score") or 0.5)
            if len(abstract) >= 10:
                evidence_items.append(
                    EvidenceItem(
                        id=_stable_evidence_id("patent", title, abstract),
                        source_ref=str(pat.get("source_ref") or f"patent:{title}#abstract"),
                        source_files=_coerce_source_files(pat.get("sources")),
                        source_type="patent",
                        role_or_project=title,
                        text=abstract,
                        existing_role_score=score,
                        impact_assessment=0.8,  # Patents have inherent technical scope impact
                        estimated_words=len(abstract.split()),
                    )
                )

    if case_studies_raw:
        for cs_idx, cs in enumerate(case_studies_raw):
            title = str(cs.get("title") or "Case Study")
            summary = str(cs.get("summary") or cs.get("description") or "").strip()
            score = float(cs.get("score") or 0.7)
            if len(summary) >= 10:
                evidence_items.append(
                    EvidenceItem(
                        id=_stable_evidence_id("case_study", title, summary),
                        source_ref=str(cs.get("source_ref") or f"case-study:{title}#summary"),
                        source_files=_coerce_source_files(cs.get("sources")),
                        source_type="case_study",
                        role_or_project=title,
                        text=summary,
                        existing_role_score=score,
                        impact_assessment=_assess_impact_metrics(summary),
                        estimated_words=len(summary.split()),
                    )
                )

    if notes_raw:
        for n_idx, note in enumerate(notes_raw):
            title = str(note.get("title") or "Note")
            text = str(note.get("text") or note.get("description") or "").strip()
            score = float(note.get("score") or 0.6)
            if len(text) >= 10:
                evidence_items.append(
                    EvidenceItem(
                        id=_stable_evidence_id("note", title, text),
                        source_ref=str(note.get("source_ref") or f"note:{title}#text"),
                        source_files=_coerce_source_files(note.get("sources")),
                        source_type="note",
                        role_or_project=title,
                        text=text,
                        existing_role_score=score,
                        impact_assessment=_assess_impact_metrics(text),
                        estimated_words=len(text.split()),
                    )
                )

    return evidence_items


def _stable_evidence_id(source_type: str, source_ref: str, text: str) -> str:
    """Create a stable opaque ID from the source identity and exact claim text."""
    digest = sha256(f"{source_type}\0{source_ref}\0{text}".encode("utf-8")).hexdigest()[:20]
    return f"ev_{digest}"


def _assess_impact_metrics(text: str) -> float:
    """Assess quantitative impact in evidence text based on metrics, numbers, and scope signals."""
    score = 0.4
    if re.search(r"\b\d+%\b", text):  # percentage improvements
        score += 0.25
    if re.search(r"\$[\d,.]+[kMB]?", text, re.IGNORECASE):  # dollar savings/revenue
        score += 0.25
    if re.search(r"\b\d+(?:\.\d+)?\b", text):  # generic numbers
        score += 0.10
    return min(1.0, score)


def _positive_keyword_match(keyword: str, text: str) -> bool:
    """Detect an exact keyword mention without a nearby preceding negation."""
    keyword = keyword.strip().lower()
    if not keyword:
        return False
    pattern = rf"(?<!\w){re.escape(keyword)}(?!\w)"
    for match in re.finditer(pattern, text):
        prefix = text[max(0, match.start() - 60):match.start()]
        if not re.search(r"\b(?:no|not|never|without|lacks?)\b(?:\s+\w+){0,3}\s*$", prefix):
            return True
    return False


def compute_requirement_supports(
    requirements: list[JobRequirement],
    evidence_items: list[EvidenceItem],
) -> None:
    """Compute semantic/keyword overlap between evidence items and requirements in-place."""
    for item in evidence_items:
        item_text_lower = item.text.lower()
        supports: list[RequirementSupport] = []

        for req in requirements:
            req_text_lower = req.text.lower()
            keyword_matches = sum(1 for kw in req.keywords if _positive_keyword_match(kw, item_text_lower))
            total_kws = max(1, len(req.keywords))
            kw_ratio = keyword_matches / total_kws

            # Token overlap fallback
            req_tokens = set(re.findall(r"\b\w{4,}\b", req_text_lower))
            item_tokens = set(re.findall(r"\b\w{4,}\b", item_text_lower))
            matched_tokens = {token for token in req_tokens & item_tokens if _positive_keyword_match(token, item_text_lower)}
            overlap = len(matched_tokens) / max(1, len(req_tokens))

            score = max(kw_ratio * 0.7 + overlap * 0.3, overlap)
            if keyword_matches:
                score = max(score, 0.25)
            if score >= 0.25:
                strength: Any = "primary" if score >= 0.60 else ("secondary" if score >= 0.40 else "supporting")
                supports.append(
                    RequirementSupport(
                        requirement_id=req.id,
                        relevance_score=round(score, 3),
                        support_strength=strength,
                        rationale=f"Matched {keyword_matches} keywords and {len(matched_tokens)} tokens",
                    )
                )

        item.supports = supports
        if supports:
            item.keyword_relevance = max(s.relevance_score for s in supports)


def _extract_role_slug_from_source_ref(source_ref: str) -> str:
    """Extract canonical role slug from a wiki/experiences/<slug>#... reference."""
    match = re.match(r"^wiki/experiences/([^/#]+)(?:#|$)", source_ref)
    return match.group(1) if match else source_ref


def _map_single_role(
    llm: Any,
    role_slug: str,
    role_items: list[EvidenceItem],
    role_meta: dict[str, str],
    requirements_text: str,
    valid_req_ids: set[str],
    prompt_template: str,
) -> tuple[float, dict[str, list[RequirementSupport]]]:
    """Map all raw bullets of a single role to job requirements in one LLM call."""
    bullets_text = "\n".join(f"- [{item.id}] {item.text}" for item in role_items)
    prompt = (
        prompt_template.replace("{ROLE_SLUG}", role_slug)
        .replace("{ROLE_TITLE}", role_meta.get("title", role_items[0].role_or_project))
        .replace("{ROLE_ORGANIZATION}", role_meta.get("organization", ""))
        .replace("{ROLE_DATES}", role_meta.get("dates_display", ""))
        .replace("{REQUIREMENTS_TEXT}", requirements_text)
        .replace("{BULLETS_TEXT}", bullets_text)
    )
    parsed: RoleEvidenceMappingOutput = invoke_structured_llm(
        llm, RoleEvidenceMappingOutput, [HumanMessage(content=prompt)]
    )
    role_score = round(max(0.0, min(1.0, parsed.role_relevance_score / 100.0)), 4)
    allowed_ev_ids = {item.id for item in role_items}
    mapped_supports: dict[str, list[RequirementSupport]] = {}
    for match in parsed.bullet_mappings:
        if match.evidence_id not in allowed_ev_ids:
            continue
        supports = [
            RequirementSupport(
                requirement_id=link.requirement_id,
                relevance_score=link.relevance_score,
                support_strength=link.support_strength,
                rationale=link.rationale,
            )
            for link in match.supports
            if link.requirement_id in valid_req_ids and link.relevance_score > 0.0
        ]
        if supports:
            mapped_supports[match.evidence_id] = supports
    return role_score, mapped_supports


def map_roles_to_requirements(
    llm: Any,
    requirements: list[JobRequirement],
    evidence_items: list[EvidenceItem],
    role_catalog: dict[str, dict[str, str]],
) -> None:
    """Run parallel per-role semantic mapping, updating experience EvidenceItem supports and role scores in-place."""
    if not requirements:
        return
    role_groups: dict[str, list[EvidenceItem]] = {}
    for item in evidence_items:
        if item.source_type == "experience":
            slug = _extract_role_slug_from_source_ref(item.source_ref)
            role_groups.setdefault(slug, []).append(item)
    if not role_groups:
        return

    requirements_text = "\n".join(
        f"- [{req.id}] ({req.priority}, weight={req.weight}) {req.text} | Keywords: {', '.join(req.keywords)}"
        for req in requirements
    )
    valid_req_ids = {req.id for req in requirements}
    prompt_template = load_prompt("role_evidence_mapper.txt")

    with ThreadPoolExecutor(max_workers=min(4, len(role_groups))) as executor:
        futures = {
            slug: executor.submit(
                _map_single_role,
                llm,
                slug,
                items,
                role_catalog.get(slug, {}),
                requirements_text,
                valid_req_ids,
                prompt_template,
            )
            for slug, items in role_groups.items()
        }
        for slug, future in futures.items():
            role_score, mapped_supports = future.result()
            for item in role_groups[slug]:
                item.existing_role_score = role_score
                item.supports = mapped_supports.get(item.id, [])


def assign_redundancy_groups(evidence_items: list[EvidenceItem]) -> None:
    """Group evidence items by semantic similarity / skill cluster keys to penalize repetitive evidence."""
    cluster_keywords = {
        "cloud_aws": ["aws", "cloud", "s3", "ec2", "lambda"],
        "cloud_azure": ["azure", "devops", "blob"],
        "k8s_container": ["kubernetes", "k8s", "docker", "container", "helm"],
        "database_sql": ["postgresql", "postgres", "sql", "mysql", "database", "orm"],
        "leadership_team": ["led", "managed", "coached", "mentored", "hired", "team", "agile"],
        "architecture_microservices": ["microservices", "architecture", "distributed", "event-driven", "kafka"],
        "ci_cd_pipeline": ["ci/cd", "pipeline", "github actions", "jenkins", "deployment"],
    }

    for item in evidence_items:
        item_lower = item.text.lower()
        assigned_group = ""
        for group_name, keywords in cluster_keywords.items():
            if sum(1 for kw in keywords if kw in item_lower) >= 2:
                assigned_group = group_name
                break
        if not assigned_group:
            # Fallback group based on source or first major noun
            tokens = re.findall(r"\b[a-zA-Z]{5,}\b", item_lower)
            assigned_group = tokens[0] if tokens else "general"

        item.redundancy_group = assigned_group
