"""Deterministic final-stage ATS & Executive CV renderer from StructuredCVDocument to Markdown."""

import datetime
import logging
import re
from typing import Any

from docx_generator import normalize_markdown_tables
from generation.formatting import robust_json_loads
from schemas.cv_models import (
    ContactHeader,
    CVRoleEntry,
    EducationItem,
    LanguageItem,
    PatentOrPublicationItem,
    ProjectItem,
    SkillCategory,
    StructuredCVDocument,
)
from utils import sanitize_ats_ascii

logger = logging.getLogger(__name__)

SLASH_VERB_MAP = {
    "Architected/deployed": "Architected and deployed",
    "Architected/implemented": "Architected and implemented",
    "Architected/launched": "Architected and launched",
    "Engineered/automated": "Engineered and automated",
    "Negotiated/executed": "Negotiated and executed",
    "Designed/implemented": "Designed and implemented",
    "Built/deployed": "Built and deployed",
}


def _clean_slash_verbs(text: str) -> str:
    """Replace mechanical slash-joined leading verbs (e.g. Architected/deployed) with natural phrasing."""
    cleaned = text.strip()
    for bad, good in SLASH_VERB_MAP.items():
        if cleaned.startswith(bad):
            cleaned = good + cleaned[len(bad):]
    return re.sub(r"^([A-Z][a-z]+ed)/([a-z]+ed)\b", r"\1 and \2", cleaned)


def _format_clickable_url(raw: str) -> str:
    """Format a bare URL or email into a Markdown hyperlink [label](url)."""
    val = raw.strip().strip("*")
    if not val:
        return ""
    if "[" in val and "](" in val:
        return val
    if "@" in val and " " not in val and not val.startswith("mailto:"):
        return f"[{val}](mailto:{val})"
    if any(domain in val.lower() for domain in ["linkedin.com", "github.com", "gitlab.com", "http://", "https://"]):
        url = val if val.startswith(("http://", "https://")) else f"https://{val}"
        label = re.sub(r"^https?://(?:www\.)?", "", url).rstrip("/")
        return f"[{label}]({url})"
    return f"**{val}**"


def _render_header(contact: ContactHeader) -> list[str]:
    """Render # Full Name and clickable contact line."""
    name = contact.full_name.strip().lstrip("# ").strip() or "Candidate"
    lines = [f"# {name}"]
    parts: list[str] = []
    if contact.location.strip():
        parts.append(f"**{contact.location.strip().strip('*')}**")
    if contact.phone.strip():
        parts.append(f"**{contact.phone.strip().strip('*')}**")
    if contact.email.strip():
        parts.append(_format_clickable_url(contact.email))
    if contact.linkedin_url.strip():
        parts.append(_format_clickable_url(contact.linkedin_url))
    if contact.github_url.strip():
        parts.append(_format_clickable_url(contact.github_url))
    if contact.portfolio_url.strip():
        parts.append(_format_clickable_url(contact.portfolio_url))
    if parts:
        lines.append(" | ".join(parts))
    return lines


def _render_summary(summary: str) -> list[str]:
    """Render ## Professional Summary."""
    clean = summary.strip()
    if not clean:
        return []
    return ["## Professional Summary", clean]


def _render_key_skills(categories: list[SkillCategory]) -> list[str]:
    """Render ## Key Skills as ATS-safe categorized bullet lines (never pipe tables)."""
    valid = [c for c in categories if c.category.strip() and c.skills]
    if not valid:
        return []
    lines = ["## Key Skills"]
    for cat in valid:
        cat_name = cat.category.strip().strip("*:")
        if cat_name.lower() == "languages":
            continue
        skills_str = ", ".join(s.strip() for s in cat.skills if s.strip())
        if skills_str:
            lines.append(f"- **{cat_name}:** {skills_str}")
    return lines if len(lines) > 1 else []


def _normalize_ats_date_range(dates: str) -> str:
    """Normalize a role date range to strict Workday-safe ASCII 'MMM YYYY - MMM YYYY' or 'YYYY - YYYY'."""
    cleaned = sanitize_ats_ascii(dates).strip().strip("*")
    if not cleaned:
        return ""
    cleaned = re.sub(r"\s*[-]+\s*", " - ", cleaned)
    cleaned = re.sub(r"\s+\bto\b\s+", " - ", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _render_single_role(role: CVRoleEntry) -> list[str]:
    """Render a single role in Workday-proof 2-line format: H3 Title, then **Company** | Location | Dates."""
    title_clean = sanitize_ats_ascii(role.title.strip().lstrip("# ").strip())
    org_clean = sanitize_ats_ascii(role.organization.strip())
    lines = [f"### {title_clean}"]

    meta_parts: list[str] = []
    if org_clean:
        meta_parts.append(f"**{org_clean}**")
    if role.location.strip():
        meta_parts.append(sanitize_ats_ascii(role.location.strip().strip("*")))
    norm_dates = _normalize_ats_date_range(role.dates_display)
    if norm_dates:
        meta_parts.append(norm_dates)

    emp_type = role.employment_type.strip()
    if emp_type and emp_type.lower() not in {"permanent", "full-time", "full time", ""}:
        clean_emp = sanitize_ats_ascii(emp_type.strip("()* "))
        if clean_emp:
            meta_parts.append(clean_emp)

    if meta_parts:
        lines.append(" | ".join(meta_parts))

    scope = role.scope_summary.strip()
    bullets = [_clean_slash_verbs(b) for b in role.bullets if b.strip()]

    if scope and not bullets:
        # Ensure every role has at least 1 ATS-parseable bullet item
        lines.append(f"- {_clean_slash_verbs(scope)}")
    else:
        if scope:
            if meta_parts:
                lines.append("")
            lines.append(scope)
        for b in bullets:
            lines.append(f"- {b}")

    if role.technologies:
        tech_str = ", ".join(t.strip().rstrip(".") for t in role.technologies if t.strip())
        if tech_str:
            lines.append(f"- **Technologies:** {tech_str}")

    return lines


def _render_earlier_career_bullets(earlier_roles: list[CVRoleEntry]) -> list[str]:
    """Render earlier_career_roles as a compact ## Earlier Career 1-line-per-role bullet list."""
    if not earlier_roles:
        return []
    lines = ["## Earlier Career"]
    for role in earlier_roles:
        title_clean = sanitize_ats_ascii(role.title.strip().lstrip("# ").strip())
        org_clean = sanitize_ats_ascii(role.organization.strip())
        loc_clean = sanitize_ats_ascii(role.location.strip().strip("*"))
        dates_clean = _normalize_ats_date_range(role.dates_display)
        header_parts = [f"**{title_clean}**"]
        if org_clean:
            header_parts.append(f"**{org_clean}**")
        if loc_clean:
            header_parts.append(loc_clean)
        if dates_clean:
            header_parts.append(dates_clean)
        summary = _clean_slash_verbs(role.bullets[0]) if role.bullets else _clean_slash_verbs(role.scope_summary)
        prefix = " | ".join(header_parts)
        lines.append(f"- {prefix}: {summary}" if summary else f"- {prefix}")
    return lines


def _render_work_experience(
    roles: list[CVRoleEntry],
    earlier_roles: list[CVRoleEntry],
    earlier_career_mode: str = "compact_h3",
) -> list[str]:
    """Render ## Work Experience with strategy-driven handling of earlier_career_roles."""
    include_h3_earlier = earlier_career_mode == "compact_h3"
    if not roles and (not earlier_roles or not include_h3_earlier):
        return []
    lines = ["## Work Experience"]
    for idx, role in enumerate(roles):
        if idx > 0:
            lines.append("")
        lines.extend(_render_single_role(role))

    if include_h3_earlier:
        for role in earlier_roles:
            if len(lines) > 1:
                lines.append("")
            compact_role = role.model_copy(update={"technologies": []})
            lines.extend(_render_single_role(compact_role))

    return lines


def _render_patents(items: list[PatentOrPublicationItem]) -> list[str]:
    """Render ## Patents & Publications."""
    if not items:
        return []
    lines = ["## Patents & Publications"]
    for item in items:
        ident = item.identifier.strip().strip("*:")
        title = item.title.strip()
        org_yr = ", ".join(p for p in [item.organization.strip(), item.year.strip()] if p)
        qual = f" ({org_yr})" if org_yr else ""
        if ident and ident.lower() not in {"publication", "whitepaper", "paper"}:
            lines.append(f"- **{ident}{qual}:** {title}")
        else:
            lines.append(f"- {title}{qual}")
    return lines


def _render_projects(items: list[ProjectItem]) -> list[str]:
    """Render ## Selected Projects with clickable URLs."""
    if not items:
        return []
    lines = ["## Selected Projects"]
    for proj in items:
        title = proj.title.strip().strip("*:")
        nature = f" ({proj.nature.strip()})" if proj.nature.strip() and proj.nature.strip() not in title else ""
        desc = proj.description.strip()
        url_part = f" ({_format_clickable_url(proj.url)})" if proj.url.strip() else ""
        lines.append(f"- **{title}{nature}:** {desc}{url_part}")
    return lines


def _render_education(items: list[EducationItem]) -> list[str]:
    """Render ## Education with ATS-safe ASCII pipe separators."""
    if not items:
        return []
    lines = ["## Education"]
    for edu in items:
        deg = edu.degree.strip().strip("*")
        inst = edu.institution.strip()
        loc = f", {edu.location.strip()}" if edu.location.strip() and edu.location.strip() not in inst else ""
        yr = edu.year.strip()
        parts = [f"**{deg}**"]
        if inst:
            parts.append(f"{inst}{loc}")
        elif loc:
            parts.append(loc.lstrip(", "))
        if yr:
            parts.append(yr)
        lines.append("- " + " | ".join(parts))
    return lines


def _normalize_language_proficiency(proficiency: str, cefr: str) -> str:
    """Normalize CEFR C2/C1/B2 labels for executive HR & ATS clarity."""
    prof_clean = proficiency.strip()
    cefr_clean = cefr.strip().upper().strip("()")
    if not cefr_clean:
        cefr_match = re.search(r"\b([ABC][12])\b", prof_clean)
        if cefr_match:
            cefr_clean = cefr_match.group(1)
            prof_clean = re.sub(r"\s*\(?[ABC][12]\)?", "", prof_clean).strip(" ,-")

    if cefr_clean == "C2" and prof_clean.lower() in {"proficient", "fluent", ""}:
        prof_clean = "Full Professional Proficiency"
    elif cefr_clean == "C1" and prof_clean.lower() in {"proficient", "advanced", ""}:
        prof_clean = "Advanced Professional Proficiency"
    elif cefr_clean == "B2" and prof_clean.lower() in {"intermediate", ""}:
        prof_clean = "Independent Working Proficiency"
    elif cefr_clean in {"A1", "A2"} and prof_clean.lower() == "beginner":
        prof_clean = "Elementary Proficiency"

    if cefr_clean and cefr_clean not in prof_clean:
        return f"{prof_clean} ({cefr_clean})" if prof_clean else cefr_clean
    return prof_clean or "Working Proficiency"


def _render_languages(items: list[LanguageItem]) -> list[str]:
    """Render dedicated ## Languages section for European/global ATS parsers."""
    if not items:
        return []
    lines = ["## Languages"]
    for item in items:
        lang = item.language.strip().strip("*:")
        if not lang:
            continue
        label = _normalize_language_proficiency(item.proficiency, item.cefr)
        lines.append(f"- **{lang}:** {label}")
    return lines if len(lines) > 1 else []


def _extract_role_year_bounds(dates_display: str) -> tuple[int, int]:
    """Return (end_year, start_year) parsed from a role's dates_display string."""
    current_year = datetime.date.today().year
    years = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", dates_display or "")]
    if re.search(r"\b(present|current|ongoing)\b", dates_display or "", re.IGNORECASE):
        end_year = current_year
        start_year = years[0] if years else current_year
        return end_year, start_year
    if len(years) >= 2:
        return years[-1], years[0]
    if len(years) == 1:
        return years[0], years[0]
    return 0, 0


def _reconcile_earlier_career_roles(
    roles: list[CVRoleEntry],
    earlier_roles: list[CVRoleEntry],
    cutoff_years: int = 15,
) -> tuple[list[CVRoleEntry], list[CVRoleEntry]]:
    """Deterministically promote any role in earlier_roles ending within cutoff_years back to experience_roles."""
    if not earlier_roles:
        return roles, earlier_roles
    current_year = datetime.date.today().year
    promoted: list[CVRoleEntry] = []
    true_earlier: list[CVRoleEntry] = []
    for role in earlier_roles:
        end_yr, _ = _extract_role_year_bounds(role.dates_display)
        if end_yr > 0 and (current_year - end_yr) < cutoff_years:
            promoted.append(role)
        else:
            true_earlier.append(role)
    if not promoted:
        return roles, true_earlier
    merged = list(roles) + promoted
    merged.sort(key=lambda r: _extract_role_year_bounds(r.dates_display), reverse=True)
    return merged, true_earlier


def render_ats_markdown(
    cv: StructuredCVDocument,
    strategy_region: str = "emea",
    earlier_career_mode: str = "compact_h3",
    cutoff_years: int = 15,
) -> str:
    """
    Deterministic Final-Stage Renderer: converts a validated StructuredCVDocument into
    100% ATS-safe, executive-grade Markdown without any LLM formatting involvement.
    """
    blocks: list[list[str]] = []
    header_block = _render_header(cv.contact)
    if header_block:
        blocks.append(header_block)

    mode = (earlier_career_mode or "compact_h3").strip().lower()
    exp_roles, early_roles = _reconcile_earlier_career_roles(
        cv.experience_roles, cv.earlier_career_roles, cutoff_years=cutoff_years
    )
    section_map: dict[str, list[str]] = {
        "summary": _render_summary(cv.professional_summary),
        "skills": _render_key_skills(cv.skill_categories),
        "experience": _render_work_experience(exp_roles, early_roles, earlier_career_mode=mode),
        "earlier_career": _render_earlier_career_bullets(early_roles) if mode == "compact_bullets" else [],
        "patents": _render_patents(cv.patents_and_publications),
        "projects": _render_projects(cv.selected_projects),
        "education": _render_education(cv.education),
        "languages": _render_languages(cv.languages),
    }

    order = ["summary", "skills", "experience", "earlier_career", "patents", "projects", "education", "languages"]
    for key in order:
        sec_lines = section_map.get(key, [])
        if sec_lines:
            blocks.append(sec_lines)

    return sanitize_ats_ascii("\n\n".join("\n".join(b) for b in blocks).strip() + "\n")


def compute_structured_cv_metrics(cv: StructuredCVDocument) -> tuple[int, int]:
    """Compute exact total words and total achievement bullet count from a StructuredCVDocument."""
    rendered = render_ats_markdown(cv)
    words = len(rendered.split())
    exp_bullets = sum(len(r.bullets) or (1 if r.scope_summary else 0) for r in cv.experience_roles)
    early_bullets = sum(len(r.bullets) or (1 if r.scope_summary else 0) for r in cv.earlier_career_roles)
    return words, exp_bullets + early_bullets


_PLACEHOLDER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[Your\s+[^\]]+\]", re.IGNORECASE),
    re.compile(r"\[Company\s+Name\]", re.IGNORECASE),
    re.compile(r"\[University\s+Name\]", re.IGNORECASE),
    re.compile(r"\[Dates\]", re.IGNORECASE),
    re.compile(r"\byour\.email@example\.com\b", re.IGNORECASE),
    re.compile(r"\b555-1234\b"),
    re.compile(r"\bUniversity of \[Your", re.IGNORECASE),
    re.compile(r"Feel free to customize", re.IGNORECASE),
)


def validate_no_cv_placeholders(text: str) -> None:
    """Fail fast if generated CV content contains template placeholders or chatbot sign-off prose."""
    for pat in _PLACEHOLDER_PATTERNS:
        match = pat.search(text)
        if match:
            raise ValueError(f"Generated CV contains forbidden template placeholder or chatbot text: {match.group(0)!r}")


def compress_structured_cv_deterministically(
    cv: StructuredCVDocument, max_pages: int
) -> StructuredCVDocument:
    """Deterministically enforce per-role bullet caps calibrated to page budget (Role 1 max 4-6, Roles 2+ max 3-4)."""
    role1_cap = 4 if max_pages == 1 else (6 if max_pages >= 3 else 5)
    other_cap = 3 if max_pages == 1 else 4
    earlier_cap = 2 if max_pages >= 3 else 1
    for idx, role in enumerate(cv.experience_roles):
        cap = role1_cap if idx == 0 else other_cap
        if len(role.bullets) > cap:
            role.bullets = role.bullets[:cap]
    for role in cv.earlier_career_roles:
        if len(role.bullets) > earlier_cap:
            role.bullets = role.bullets[:earlier_cap]
    return cv


def parse_and_render_structured_cv(
    raw_content: str,
    region: str = "emea",
    max_pages: int | None = None,
    earlier_career_mode: str = "compact_h3",
    cutoff_years: int = 15,
) -> tuple[dict[str, Any] | None, str]:
    """Validate StructuredCVDocument JSON if present, reject placeholders, and render ATS-safe Markdown."""
    if "{" in raw_content and "}" in raw_content:
        try:
            data = robust_json_loads(raw_content)
            if isinstance(data, dict) and any(
                k in data for k in ("professional_summary", "experience_roles", "skill_categories")
            ):
                cv_doc = StructuredCVDocument.model_validate(data)
                if max_pages is not None:
                    cv_doc = compress_structured_cv_deterministically(cv_doc, max_pages)
                rendered_md = render_ats_markdown(
                    cv_doc,
                    strategy_region=region,
                    earlier_career_mode=earlier_career_mode,
                    cutoff_years=cutoff_years,
                )
                validate_no_cv_placeholders(rendered_md)
                return cv_doc.model_dump(), rendered_md
        except ValueError:
            raise
        except Exception as e:
            logger.debug("Output was not StructuredCVDocument JSON (%s); using normalized markdown.", e)

    cleaned = raw_content
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:markdown)?\n", "", cleaned)
        cleaned = re.sub(r"\n```$", "", cleaned).strip()
    rendered_fallback = sanitize_ats_ascii(normalize_markdown_tables(cleaned))
    validate_no_cv_placeholders(rendered_fallback)
    return None, rendered_fallback

