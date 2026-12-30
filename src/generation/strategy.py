"""Strategy resolution for regional location conventions and career track archetypes."""

import logging
from pathlib import Path
import re
from typing import Any
import yaml
from kb_config import get_strategy_default

logger = logging.getLogger(__name__)


def _slugify_org_name(name: str) -> str:
    """Convert an organization name into a kebab-case slug."""
    cleaned = re.sub(r"[^a-z0-9\s\-]", "", name.strip().lower())
    return re.sub(r"[\s_]+", "-", cleaned).strip("-")


_VALID_POSTING_TYPES = {
    "direct_employer", "recruitment_agency", "confidential_employer",
    "confidential_client", "generic_profile", "unknown",
}


def resolve_target_employer_slug(data: dict[str, Any]) -> tuple[str, str, str, str]:
    """Return (org_type, agency, employer, archive_slug): employer -> agency -> generic -> confidential."""
    org_type = str(data.get("posting_organization_type") or "direct_employer").strip().lower()
    if org_type not in _VALID_POSTING_TYPES:
        org_type = "direct_employer"
    agency_name = str(data.get("recruitment_agency_name") or "").strip()
    employer_name = str(data.get("target_employer_name") or "").strip()
    raw_slug = str(data.get("target_organization_slug") or "").strip().lower()
    agency_slug = _slugify_org_name(agency_name) if agency_name else ""
    employer_slug = _slugify_org_name(employer_name) if employer_name else ""

    if org_type == "generic_profile":
        return org_type, "", "", "generic"
    if employer_slug:
        bad = {"", "unknown-company", "confidential-employer", agency_slug}
        return org_type, agency_name, employer_name, (employer_slug if raw_slug in bad else raw_slug)
    if org_type == "recruitment_agency" and agency_slug:
        return org_type, agency_name, "", agency_slug
    if org_type in {"recruitment_agency", "confidential_employer", "confidential_client"}:
        return org_type, agency_name, "", "confidential-employer"
    return org_type, agency_name, employer_name, raw_slug or "unknown-company"


def build_role_context_info(
    state: dict[str, Any],
    subject_info: str,
    voice_guide: str,
    locations: list[str],
    expectations: str,
    max_pages: int,
    region: str,
    strategy_text: str,
    track: str,
    track_strategy_text: str,
) -> str:
    """Format the unified ROLE CONTEXT, regional strategy, and career track block for the Drafter."""
    voice_block = f"\n--- CANDIDATE VOICE & STYLE GUIDE ---\n{voice_guide}\n" if voice_guide else ""
    strat_meta = state.get("strategy_metadata")
    ec_policy = getattr(strat_meta, "earlier_career_policy", None)
    ec_line = (
        f"Earlier Career Policy: cutoff_years_since_end={ec_policy.cutoff_years_since_end}, "
        f"anchor_tenure_min_years={ec_policy.anchor_tenure_min_years}, "
        f"render_mode={ec_policy.render_mode}\n"
        if ec_policy is not None
        else ""
    )
    lang_locale = str(getattr(strat_meta, "language_locale", "") or "").strip()
    locale_line = (
        f"Language / Spelling Standard: {lang_locale} "
        f"({'US English' if lang_locale.lower() == 'en-us' else 'UK English' if lang_locale.lower() == 'en-gb' else lang_locale})\n"
        if lang_locale
        else ""
    )
    return (
        f"\n--- SUBJECT PROFILE (The Truth Source for Contact/Bio) ---\n{subject_info}\n{voice_block}"
        f"\n--- ROLE CONTEXT ---\n"
        f"Career Stream: {state.get('career_stream', 'professional_ic')} | "
        f"Career Level: {state.get('career_level', 'senior')}\n"
        f"Work Mode: {state.get('work_mode', 'unspecified')} | "
        f"Contract: {state.get('employment_contract', 'unspecified')}\n"
        f"Host Country: {state.get('host_country') or 'Unspecified'} | "
        f"Target Locations: {', '.join(locations)}\n"
        f"Job Family: {state.get('job_family', '')} | "
        f"Industry: {state.get('industry_domain', '')} | "
        f"Archetype: {state.get('employer_archetype', 'enterprise_corporate')}\n"
        f"CV Format Expectations: {expectations}\n"
        f"Target Page Budget: {max_pages} Page(s)\n"
        f"{locale_line}"
        f"{ec_line}"
        f"\n--- REGIONAL TAILORING STRATEGY ({region.upper()}) ---\n{strategy_text}\n"
        f"\n--- CAREER TRACK STRATEGY ({track.upper()}) ---\n{track_strategy_text}\n"
    )


def _parse_yaml_frontmatter(content: str) -> dict[str, Any]:
    """Extract and parse YAML frontmatter from markdown content."""
    if not isinstance(content, str):
        return {}
    fm_match = re.match(r"^---\n(.*?)\n---", content, re.DOTALL)
    if not fm_match:
        return {}
    try:
        parsed = yaml.safe_load(fm_match.group(1))
    except yaml.YAMLError as exc:
        raise ValueError("Invalid strategy YAML frontmatter.") from exc
    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ValueError("Strategy YAML frontmatter must be a mapping.")
    return parsed


def discover_available_strategies(wiki_dir: Path) -> tuple[list[str], list[str]]:
    """Discover available location and track strategies from the wiki."""
    strategies_dir = wiki_dir / "wiki" / "strategies"
    available_locations: list[str] = []
    available_tracks: list[str] = []

    dir_exists = strategies_dir.exists()
    if isinstance(dir_exists, bool) and not dir_exists:
        return available_locations, available_tracks

    loc_dir = strategies_dir / "locations"
    if isinstance(loc_dir.is_dir(), bool) and loc_dir.is_dir():
        available_locations = [
            f.stem.replace("strategy-", "")
            for f in loc_dir.glob("*.md")
            if not getattr(f, "name", "").startswith(".")
        ]

    if not available_locations:
        available_locations = [
            f.stem.replace("strategy-", "")
            for f in strategies_dir.glob("strategy-*.md")
            if not getattr(f, "name", "").startswith(".")
        ]

    track_dir = strategies_dir / "tracks"
    if isinstance(track_dir.is_dir(), bool) and track_dir.is_dir():
        available_tracks = [
            f.stem.replace("track-", "")
            for f in track_dir.glob("*.md")
            if not getattr(f, "name", "").startswith(".")
        ]

    clean_locations = sorted(list(set(str(x) for x in available_locations if x)))
    clean_tracks = sorted(list(set(str(x) for x in available_tracks if x)))
    return clean_locations, clean_tracks


def _find_location_strategy_file(wiki_dir: Path, name: str) -> Path | None:
    """Helper to locate a regional strategy file across locations/ and root strategies/."""
    candidates = [
        wiki_dir / "wiki" / "strategies" / "locations" / f"{name}.md",
        wiki_dir / "wiki" / "strategies" / "locations" / f"strategy-{name}.md",
        wiki_dir / "wiki" / "strategies" / f"strategy-{name}.md",
        wiki_dir / "wiki" / "strategies" / f"{name}.md",
    ]
    for c in candidates:
        res = c.exists()
        if isinstance(res, bool) and res:
            return c
    return None


def _match_location_alias(wiki_dir: Path, region_lower: str) -> Path | None:
    """Matches regional keywords to available location strategies."""
    if any(kw in region_lower for kw in ["uk", "london", "united kingdom", "ireland"]):
        return _find_location_strategy_file(wiki_dir, "ireland")
    if any(kw in region_lower for kw in ["germany", "dach", "berlin", "munich"]):
        return _find_location_strategy_file(wiki_dir, "germany")
    if any(kw in region_lower for kw in ["netherlands", "amsterdam"]):
        return _find_location_strategy_file(wiki_dir, "netherlands")
    if any(kw in region_lower for kw in ["us", "usa", "america", "united states", "tech"]):
        return _find_location_strategy_file(wiki_dir, "us-tech")
    if any(kw in region_lower for kw in ["remote", "global"]):
        return _find_location_strategy_file(wiki_dir, "global-remote") or _find_location_strategy_file(wiki_dir, "remote")
    if any(kw in region_lower for kw in ["emea", "europe"]):
        return _find_location_strategy_file(wiki_dir, "emea")
    return None


def resolve_regional_strategy(wiki_dir: Path, region: str) -> tuple[str, str]:
    """Resolve the regional strategy file and template css."""
    region_lower = region.lower().strip()
    strategy_file = _find_location_strategy_file(wiki_dir, region_lower)
    if not strategy_file:
        strategy_file = _match_location_alias(wiki_dir, region_lower)

    if not strategy_file:
        default_strategy = get_strategy_default()
        strategy_file = _find_location_strategy_file(wiki_dir, default_strategy) or _find_location_strategy_file(
            wiki_dir, "emea"
        )

    strategy_text = ""
    pdf_template = "templates/base.css"
    if strategy_file:
        file_exists = strategy_file.exists()
        if isinstance(file_exists, bool) and file_exists:
            raw_text = strategy_file.read_text(encoding="utf-8")
            if isinstance(raw_text, str):
                strategy_text = raw_text
                if strategy_text.startswith("---"):
                    fm = _parse_yaml_frontmatter(strategy_text)
                    if fm and "pdf_template" in fm:
                        pdf_template = str(fm["pdf_template"]).strip()

    return strategy_text, pdf_template


def _find_track_strategy_file(wiki_dir: Path, name: str) -> Path | None:
    """Helper to locate a career track strategy file."""
    candidates = [
        wiki_dir / "wiki" / "strategies" / "tracks" / f"{name}.md",
        wiki_dir / "wiki" / "strategies" / "tracks" / f"track-{name}.md",
        wiki_dir / "wiki" / "strategies" / f"track-{name}.md",
        wiki_dir / "wiki" / "strategies" / f"{name}.md",
    ]
    for c in candidates:
        res = c.exists()
        if isinstance(res, bool) and res:
            return c
    return None


def _match_track_alias(wiki_dir: Path, track_lower: str) -> Path | None:
    """Matches track keywords to available track strategies using word boundaries."""
    if re.search(r"\b(executive|vp|vice president|cto|head of|c-level|chief|director|unit lead)\b", track_lower):
        return _find_track_strategy_file(wiki_dir, "executive")
    if re.search(r"\b(manager|management|em)\b", track_lower):
        return _find_track_strategy_file(wiki_dir, "engineering-management")
    if re.search(r"\b(staff|principal|architect|tech lead)\b", track_lower):
        return _find_track_strategy_file(wiki_dir, "staff-principal")
    if re.search(r"\b(startup|founding|founder)\b", track_lower):
        return _find_track_strategy_file(wiki_dir, "startup-founding-engineer")
    if re.search(r"\b(engineer|developer|software|backend|frontend|full[- ]stack|solutions)\b", track_lower):
        return _find_track_strategy_file(wiki_dir, "general-engineering")
    return None


_COUNTRY_SIGNAL_MAP: list[tuple[str, tuple[str, ...]]] = [
    ("netherlands", ("netherlands", "amsterdam", "hilversum", "rotterdam", "utrecht", "eindhoven", "the hague", "randstad", "north holland", "south holland")),
    ("germany", ("germany", "berlin", "munich", "münchen", "frankfurt", "hamburg", "stuttgart", "cologne", "dach", "austria", "vienna", "switzerland", "zurich")),
    ("ireland", ("ireland", "dublin", "limerick", "cork", "galway", "shannon")),
    ("uk", ("united kingdom", "london", "manchester", "edinburgh", "cambridge", "bristol", "england", "scotland")),
    ("us-tech", ("united states", "san francisco", "new york", "seattle", "austin", "boston", "silicon valley", "california")),
]


def _load_strategy_frontmatters(wiki_dir: Path | None, subdir: str) -> dict[str, dict[str, Any]]:
    """Dynamically load YAML frontmatter dicts for all strategy files in wiki/strategies/<subdir>/."""
    result: dict[str, dict[str, Any]] = {}
    if wiki_dir is None:
        return result
    folder = wiki_dir / "wiki" / "strategies" / subdir
    if not (isinstance(folder.is_dir(), bool) and folder.is_dir()):
        return result
    for f in folder.glob("*.md"):
        if f.name.startswith("."):
            continue
        slug = f.stem.replace("strategy-", "").replace("track-", "").lower()
        result[slug] = _parse_yaml_frontmatter(f.read_text(encoding="utf-8"))
    return result


def _match_frontmatter_location(
    search_blob: str,
    loc_fms: dict[str, dict[str, Any]],
    avail_set: set[str],
) -> str | None:
    """Match a search string against dynamically loaded strategy frontmatter region/regions lists."""
    broad = {"emea", "europe", "global", "global-remote", "remote", "eu"}
    for slug, fm in sorted(loc_fms.items()):
        if slug in broad or (avail_set and slug not in avail_set):
            continue
        regions_raw = fm.get("regions") if "regions" in fm else fm.get("region", [])
        tokens = [slug]
        if isinstance(regions_raw, list):
            tokens.extend(str(r).strip().lower() for r in regions_raw if r)
        elif regions_raw:
            tokens.append(str(regions_raw).strip().lower())
        if any(tok and re.search(r"\b" + re.escape(tok) + r"\b", search_blob) for tok in tokens):
            return slug
    return None


def reconcile_location_strategy(
    suggested_region: str,
    locations: list[str],
    jd: str,
    available_locations: list[str],
    default_strategy: str = "emea",
    host_country: str | None = None,
    work_mode: str = "unspecified",
    wiki_dir: Path | None = None,
) -> str:
    """Deterministically resolve the most specific location strategy using host_country, frontmatter metadata, and work_mode."""
    avail_set = {loc.lower() for loc in available_locations}
    region = (suggested_region or "").strip().lower()
    broad_fallbacks = {"", "emea", "europe", "global", "global-remote", "remote", "eu"}

    if not avail_set:
        return region or default_strategy

    if region and region not in broad_fallbacks and region in avail_set:
        return region

    header_text = "\n".join(jd.splitlines()[:15])
    search_blob = f"{host_country or ''}\n{' '.join(locations)}\n{header_text}".lower()

    # 1. Dynamic frontmatter match across any country strategy in the candidate's wiki (e.g. france.md, netherlands.md)
    loc_fms = _load_strategy_frontmatters(wiki_dir, "locations")
    fm_match = _match_frontmatter_location(search_blob, loc_fms, avail_set)
    if fm_match:
        return fm_match

    # 2. Direct stem match on host_country / locations against available_locations
    for loc_slug in sorted(avail_set - broad_fallbacks):
        if re.search(r"\b" + re.escape(loc_slug) + r"\b", search_blob):
            return loc_slug

    # 3. Common city/country alias match for standard templates
    for target_strategy, keywords in _COUNTRY_SIGNAL_MAP:
        if target_strategy not in avail_set:
            if target_strategy == "uk" and "ireland" in avail_set:
                target_strategy = "ireland"
            else:
                continue
        if any(re.search(r"\b" + re.escape(kw) + r"\b", search_blob) for kw in keywords):
            return target_strategy

    # 4. If explicitly remote with no host country, prefer global-remote / remote when available
    if not host_country and (work_mode or "").lower() == "remote":
        for remote_slug in ("global-remote", "remote"):
            if remote_slug in avail_set:
                return remote_slug

    return region or default_strategy


def _classify_track_kind(slug: str, fm: dict[str, Any]) -> str:
    """Classify a wiki track file into universal stream kind: executive | management | startup | lead_ic | ic."""
    blob = f"{slug} {fm.get('title', '')} {fm.get('archetype', '')}".lower()
    explicit_stream = str(fm.get("career_stream", "")).strip().lower()
    raw_levels = fm.get("career_levels") or fm.get("seniority_levels") or []
    levels_low = {str(lv).strip().lower() for lv in (raw_levels if isinstance(raw_levels, list) else [raw_levels])}

    if explicit_stream == "executive":
        return "executive"
    if explicit_stream == "people_management":
        return "management"
    if explicit_stream in {"professional_ic", "operations_support"}:
        if "lead_principal" in levels_low or re.search(r"\b(staff|principal|architect|lead)\b", blob):
            return "lead_ic"
        if re.search(r"\b(startup|founding|founder)\b", blob):
            return "startup"
        return "ic"
    if re.search(r"\b(executive|vp|cto|cfo|coo|cmo|ciso|cio|chro|c-level|director|head of)\b", blob):
        return "executive"
    if re.search(r"\b(management|manager)\b", blob):
        return "management"
    if re.search(r"\b(startup|founding|founder)\b", blob):
        return "startup"
    if re.search(r"\b(staff|principal|architect|lead)\b", blob):
        return "lead_ic"
    return "ic"


def _first_track_of(
    kind_to_tracks: dict[str, list[str]], fallback_track: str, avail_set: set[str], *kinds: str
) -> str:
    """Return the first available track slug matching any of the given kinds."""
    for k in kinds:
        if kind_to_tracks.get(k):
            return kind_to_tracks[k][0]
    return fallback_track if fallback_track in avail_set else ""


def _reconcile_by_career_stream(
    stream: str,
    level: str,
    archetype: str,
    kind_to_tracks: dict[str, list[str]],
    fallback_track: str,
    avail_set: set[str],
) -> str | None:
    """Resolve a track slug from structured HR career_stream, career_level, and employer_archetype."""
    if not stream:
        return None
    if archetype == "early_stage_startup" and kind_to_tracks.get("startup"):
        return kind_to_tracks["startup"][0]
    if stream == "executive":
        return _first_track_of(kind_to_tracks, fallback_track, avail_set, "executive", "management")
    if stream == "people_management":
        return _first_track_of(kind_to_tracks, fallback_track, avail_set, "management", "executive")
    if stream in {"professional_ic", "operations_support"}:
        kinds = ("lead_ic", "ic") if level == "lead_principal" else ("ic", "lead_ic")
        return _first_track_of(kind_to_tracks, fallback_track, avail_set, *kinds)
    return None


def _reconcile_by_role_title(
    target_role: str,
    track: str,
    avail_set: set[str],
    track_fms: dict[str, dict[str, Any]],
    kind_to_tracks: dict[str, list[str]],
) -> str:
    """Fallback track reconciliation using target_role title keywords."""
    role_lower = (target_role or "").strip().lower()
    role_patterns: list[tuple[str, tuple[str, ...]]] = [
        (r"\b(founding|co-founder|cofounder)\b", ("startup", "ic")),
        (r"\b(vp|vice president|cto|cfo|coo|cmo|ciso|cio|chro|chief|director|head of|unit lead|c-level)\b", ("executive", "management")),
        (r"\b(manager)\b", ("management", "executive")),
        (r"\b(staff|principal|distinguished|architect|tech lead)\b", ("lead_ic", "ic")),
    ]
    for pattern, kinds in role_patterns:
        if re.search(pattern, role_lower):
            return _first_track_of(kind_to_tracks, track, avail_set, *kinds)
    if track in avail_set and _classify_track_kind(track, track_fms.get(track, {})) in {"ic", "lead_ic"}:
        return track
    return _first_track_of(kind_to_tracks, track, avail_set, "ic", "lead_ic") or track


def reconcile_track_strategy(
    suggested_track: str,
    target_role: str,
    available_tracks: list[str],
    career_stream: str = "",
    career_level: str = "",
    employer_archetype: str = "",
    wiki_dir: Path | None = None,
) -> str:
    """Dynamically match universal HR Job Architecture facts (career_stream, career_level) to available wiki tracks."""
    if not available_tracks:
        return ""

    avail_set = {t.lower() for t in available_tracks}
    track = (suggested_track or "").strip().lower()
    track_fms = _load_strategy_frontmatters(wiki_dir, "tracks")
    kind_to_tracks: dict[str, list[str]] = {}
    for slug in sorted(avail_set):
        kind = _classify_track_kind(slug, track_fms.get(slug, {}))
        kind_to_tracks.setdefault(kind, []).append(slug)

    stream_match = _reconcile_by_career_stream(
        (career_stream or "").strip().lower(),
        (career_level or "").strip().lower(),
        (employer_archetype or "").strip().lower(),
        kind_to_tracks,
        track,
        avail_set,
    )
    if stream_match is not None:
        return stream_match

    return _reconcile_by_role_title(target_role, track, avail_set, track_fms, kind_to_tracks)


def resolve_track_strategy(wiki_dir: Path, track: str) -> str:
    """Resolve the career track strategy file content."""
    track_lower = track.lower().strip()
    strategy_file = _find_track_strategy_file(wiki_dir, track_lower)
    if not strategy_file:
        strategy_file = _match_track_alias(wiki_dir, track_lower)

    if not strategy_file:
        strategy_file = (
            _find_track_strategy_file(wiki_dir, "engineering-management")
            or _find_track_strategy_file(wiki_dir, "general-engineering")
        )

    if strategy_file:
        file_exists = strategy_file.exists()
        if isinstance(file_exists, bool) and file_exists:
            raw_text = strategy_file.read_text(encoding="utf-8")
            if isinstance(raw_text, str):
                return raw_text

    return ""
