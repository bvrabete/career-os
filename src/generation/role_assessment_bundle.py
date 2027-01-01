"""Lossless, snapshot-exact Stage 2A role-bundle builder consuming kb-validate-clean wiki records."""

from pathlib import Path
from typing import Any

from generation.role_assessment_spans import (
    build_line_offsets,
    classify_linked_section_kind,
    extract_inline_tags,
    extract_markdown_blocks,
    find_frontmatter_end_line,
    locate_context_card_yaml_span,
    make_passage_id,
    resolve_passage_from_snapshot as resolve_passage_from_snapshot,
    resolve_passage_tenure_membership,
    sha256_text,
)
from kb_validate import (
    ASSET_FOLDERS,
    validate_role_bundle_inputs,
)
from kb_validate_body import split_markdown_frontmatter
from schemas.assessment_models import (
    AllAssetKind,
    AssessmentSourcePassage,
    InspectionDepth,
    LinkedAssetKind,
    LinkedAssetSource,
    PassageSourceKind,
    RoleAssessmentInputBundle,
)
from schemas.wiki_input_models import (
    StrictCaseStudyFrontmatter,
    StrictExperienceFrontmatter,
    StrictPatentFrontmatter,
    StrictProjectFrontmatter,
    StrictPublicationFrontmatter,
    TenureScopeEntry,
)
from utils import extract_wikilink_list, extract_wikilink_slug, validate_path

FOLDER_TO_ASSET_KIND: dict[str, LinkedAssetKind] = {
    "case-studies": "case_study",
    "projects": "project",
    "patents": "patent",
    "publications": "publication",
}


def _format_dates_display(start: str, end: str) -> str | None:
    s = start.strip()
    e = end.strip()
    if s and e:
        return f"{s} - {e}"
    return s or e or None


def _build_passage(
    *,
    raw_text: str,
    bundle_role_slug: str,
    source_role_slugs: list[str],
    source_dates_display: str | None,
    wiki_rel_path: str,
    section_path: list[str],
    start_line: int,
    end_line: int,
    start_char: int,
    end_char: int,
    source_kind: PassageSourceKind,
    asset_kind: AllAssetKind,
    asset_slug: str,
    asset_delivery_status: str | None,
    asset_status_notes: str | None,
    asset_candidate_attribution: str | None,
    asset_attribution_notes: str | None,
    source_files: list[str],
    parsed_context_card: Any = None,
) -> AssessmentSourcePassage:
    verbatim_text = raw_text[start_char:end_char]
    snapshot_rel_path = f"inputs/sources/{wiki_rel_path}"
    source_ref = f"{wiki_rel_path}:L{start_line}-L{end_line}"
    p_status, p_attr = (None, None) if source_kind == "linked_context_card" else extract_inline_tags(verbatim_text)
    p_role_slugs, role_membership = resolve_passage_tenure_membership(
        section_path, verbatim_text, source_role_slugs, bundle_role_slug
    )
    return AssessmentSourcePassage(
        passage_id=make_passage_id(
            bundle_role_slug, snapshot_rel_path, section_path, start_char, end_char, verbatim_text
        ),
        bundle_role_slug=bundle_role_slug,
        source_role_slugs=list(source_role_slugs),
        passage_role_slugs=p_role_slugs,
        role_membership=role_membership,
        source_dates_display=source_dates_display,
        snapshot_rel_path=snapshot_rel_path,
        start_line=start_line,
        end_line=end_line,
        start_char=start_char,
        end_char=end_char,
        source_ref=source_ref,
        section_path=list(section_path),
        source_kind=source_kind,
        asset_kind=asset_kind,
        asset_slug=asset_slug,
        asset_delivery_status=asset_delivery_status,
        asset_status_notes=asset_status_notes,
        asset_candidate_attribution=asset_candidate_attribution,
        asset_attribution_notes=asset_attribution_notes,
        passage_delivery_status=p_status or asset_delivery_status,
        passage_attribution=p_attr,
        parsed_context_card=parsed_context_card,
        source_files=list(source_files),
        verbatim_text=verbatim_text,
    )


def _find_matching_tenure_scope(fm: StrictProjectFrontmatter, role_slug: str) -> TenureScopeEntry | None:
    for entry in fm.tenure_scopes:
        if entry.experience == role_slug:
            return entry
    return None


def _load_linked_asset(
    path: Path,
    folder: str,
    role_slug: str,
    expand_set: set[str],
    include_full_system_context: bool,
) -> LinkedAssetSource:
    safe_path = validate_path(path)
    raw_text = safe_path.read_text(encoding="utf-8")
    fm_dict, _body, err = split_markdown_frontmatter(raw_text)
    if err or fm_dict is None:
        raise ValueError(f"Invalid frontmatter in validated asset {safe_path}: {err}")

    wiki_rel_path = f"wiki/{folder}/{safe_path.name}"
    asset_kind = FOLDER_TO_ASSET_KIND[folder]
    line_rows = build_line_offsets(raw_text)
    fm_end_line = find_frontmatter_end_line(line_rows)

    title = safe_path.stem
    dates_display: str | None = None
    related_exps: list[str] = []
    delivery_status: str | None = None
    status_notes: str | None = None
    candidate_attribution: str | None = None
    attribution_notes: str | None = None
    sources: list[str] = []
    inspection_depth: InspectionDepth = "full_text"
    passages: list[AssessmentSourcePassage] = []

    if asset_kind == "case_study":
        cs = StrictCaseStudyFrontmatter.model_validate(fm_dict)
        title = cs.title
        dates_display = _format_dates_display(cs.dates.start, cs.dates.end)
        related_exps = [cs.related_experience]
        delivery_status = cs.delivery_status
        status_notes = cs.status_notes
        candidate_attribution = cs.candidate_attribution
        attribution_notes = cs.attribution_notes
        sources = list(cs.sources)
        use_card_only = (
            cs.candidate_attribution == "system_context_only"
            and not include_full_system_context
            and safe_path.stem not in expand_set
        )
        if use_card_only and cs.context_card is not None:
            inspection_depth = "context_card_only"
            s_line, e_line, s_char, e_char = locate_context_card_yaml_span(raw_text, line_rows)
            passages.append(
                _build_passage(
                    raw_text=raw_text,
                    bundle_role_slug=role_slug,
                    source_role_slugs=related_exps,
                    source_dates_display=dates_display,
                    wiki_rel_path=wiki_rel_path,
                    section_path=["frontmatter", "context_card"],
                    start_line=s_line,
                    end_line=e_line,
                    start_char=s_char,
                    end_char=e_char,
                    source_kind="linked_context_card",
                    asset_kind="case_study",
                    asset_slug=safe_path.stem,
                    asset_delivery_status=delivery_status,
                    asset_status_notes=status_notes,
                    asset_candidate_attribution=candidate_attribution,
                    asset_attribution_notes=attribution_notes,
                    source_files=sources,
                    parsed_context_card=cs.context_card,
                )
            )
    elif asset_kind == "project":
        proj = StrictProjectFrontmatter.model_validate(fm_dict)
        title = proj.title
        dates_display = _format_dates_display(proj.dates.start, proj.dates.end)
        related_exps = proj.declared_experience_slugs()
        delivery_status = proj.status
        sources = list(proj.sources)
        scope_entry = _find_matching_tenure_scope(proj, role_slug)
        if scope_entry is not None:
            candidate_attribution = scope_entry.candidate_attribution
            attribution_notes = scope_entry.summary
            if scope_entry.contribution_dates is not None:
                c_start, c_end = scope_entry.contribution_dates.start, scope_entry.contribution_dates.end
                dates_display = (
                    f"{dates_display} (role contribution: {c_start} - {c_end})"
                    if dates_display
                    else _format_dates_display(c_start, c_end)
                )
    elif asset_kind == "patent":
        pat = StrictPatentFrontmatter.model_validate(fm_dict)
        title = pat.title
        parts = [p for p in (f"filed {pat.filed}" if pat.filed else "", f"granted {pat.granted}" if pat.granted else "") if p]
        dates_display = ", ".join(parts) or None
        related_exps = [pat.related_experience] if pat.related_experience else []
        sources = list(pat.sources)
    else:
        pub = StrictPublicationFrontmatter.model_validate(fm_dict)
        title = pub.title
        dates_display = pub.date or None
        related_exps = [pub.related_experience] if pub.related_experience else []
        sources = list(pub.sources)

    if inspection_depth == "full_text":
        blocks, _ = extract_markdown_blocks(raw_text, line_rows, fm_end_line, exclude_narrative=False)
        for sec_path, s_line, e_line, s_char, e_char in blocks:
            passages.append(
                _build_passage(
                    raw_text=raw_text,
                    bundle_role_slug=role_slug,
                    source_role_slugs=related_exps,
                    source_dates_display=dates_display,
                    wiki_rel_path=wiki_rel_path,
                    section_path=sec_path,
                    start_line=s_line,
                    end_line=e_line,
                    start_char=s_char,
                    end_char=e_char,
                    source_kind=classify_linked_section_kind(sec_path),
                    asset_kind=asset_kind,
                    asset_slug=safe_path.stem,
                    asset_delivery_status=delivery_status,
                    asset_status_notes=status_notes,
                    asset_candidate_attribution=candidate_attribution,
                    asset_attribution_notes=attribution_notes,
                    source_files=sources,
                )
            )

    return LinkedAssetSource(
        asset_kind=asset_kind,
        slug=safe_path.stem,
        title=title,
        source_ref=wiki_rel_path,
        snapshot_rel_path=f"inputs/sources/{wiki_rel_path}",
        file_sha256=sha256_text(raw_text),
        dates_display=dates_display,
        related_experiences=related_exps,
        delivery_status=delivery_status,
        status_notes=status_notes,
        candidate_attribution=candidate_attribution,
        attribution_notes=attribution_notes,
        inspection_depth=inspection_depth,
        sources=sources,
        passages=passages,
    )


def _discover_linked_asset_paths(
    wiki_dir: Path, role_slug: str, exp_fm: StrictExperienceFrontmatter
) -> list[tuple[str, Path]]:
    """Collect sorted unique (folder, path) pairs linked to role_slug via forward or authoritative reverse links."""
    discovered: dict[str, tuple[str, Path]] = {}
    for field_name, folder in ASSET_FOLDERS.items():
        folder_dir = validate_path(wiki_dir / "wiki" / folder)
        if not folder_dir.exists():
            continue
        forward_refs = {s.lower() for s in getattr(exp_fm, field_name)}
        for path in sorted(folder_dir.glob("*.md")):
            safe_path = validate_path(path)
            fm_dict, _body, err = split_markdown_frontmatter(safe_path.read_text(encoding="utf-8"))
            if err or not fm_dict:
                continue
            keys = {safe_path.stem.lower()}
            for id_key in ("id", "number"):
                val = str(fm_dict.get(id_key) or "").strip().lower()
                if val:
                    keys.add(val)
            declared: set[str] = set()
            for key in ("related_experience", "tenure"):
                slug = extract_wikilink_slug(fm_dict.get(key))
                if slug:
                    declared.add(slug)
            declared.update(extract_wikilink_list(fm_dict.get("tenures")))
            scopes = fm_dict.get("tenure_scopes")
            if isinstance(scopes, list):
                for entry in scopes:
                    if isinstance(entry, dict):
                        slug = extract_wikilink_slug(entry.get("experience"))
                        if slug:
                            declared.add(slug)
            if (keys & forward_refs) or (role_slug in declared):
                discovered[f"{folder}/{safe_path.name}"] = (folder, safe_path)
    return [discovered[k] for k in sorted(discovered)]


def build_role_assessment_bundle(
    wiki_dir: Path,
    role_slug: str,
    expand_assets: list[str] | None = None,
    include_full_system_context: bool = False,
) -> RoleAssessmentInputBundle:
    """Validate role bundle inputs via kb-validate and construct a lossless snapshot-indexed Stage 2A bundle."""
    safe_wiki = validate_path(wiki_dir)
    val_report = validate_role_bundle_inputs(safe_wiki, role_slug)
    if not val_report.is_valid:
        details = "; ".join(f"{e.file_path} [{e.rule_code}] {e.message}" for e in val_report.errors)
        raise ValueError(f"Role bundle '{role_slug}' failed pre-flight kb-validate: {details}")

    exp_path = validate_path(safe_wiki / "wiki" / "experiences" / f"{role_slug}.md")
    raw_text = exp_path.read_text(encoding="utf-8")
    fm_dict, _body, _err = split_markdown_frontmatter(raw_text)
    if fm_dict is None:
        raise ValueError(f"Missing frontmatter in {exp_path}")
    exp_fm = StrictExperienceFrontmatter.model_validate(fm_dict)
    eff_dates = exp_fm.effective_dates()
    dates_display = _format_dates_display(eff_dates.start, eff_dates.end)
    wiki_rel_path = f"wiki/experiences/{exp_path.name}"

    line_rows = build_line_offsets(raw_text)
    fm_end_line = find_frontmatter_end_line(line_rows)
    blocks, excluded_narratives = extract_markdown_blocks(raw_text, line_rows, fm_end_line, exclude_narrative=True)

    context_passages: list[AssessmentSourcePassage] = []
    achievement_passages: list[AssessmentSourcePassage] = []
    for sec_path, s_line, e_line, s_char, e_char in blocks:
        is_context = any(h.lower() == "## context" for h in sec_path)
        kind: PassageSourceKind = "role_context" if is_context else "role_achievement"
        passage = _build_passage(
            raw_text=raw_text,
            bundle_role_slug=role_slug,
            source_role_slugs=[role_slug],
            source_dates_display=dates_display,
            wiki_rel_path=wiki_rel_path,
            section_path=sec_path,
            start_line=s_line,
            end_line=e_line,
            start_char=s_char,
            end_char=e_char,
            source_kind=kind,
            asset_kind="experience",
            asset_slug=role_slug,
            asset_delivery_status=None,
            asset_status_notes=None,
            asset_candidate_attribution=None,
            asset_attribution_notes=None,
            source_files=list(exp_fm.sources),
        )
        if is_context:
            context_passages.append(passage)
        else:
            achievement_passages.append(passage)

    expand_set = {slug.strip() for slug in (expand_assets or []) if slug.strip()}
    linked_assets = [
        _load_linked_asset(path, folder, role_slug, expand_set, include_full_system_context)
        for folder, path in _discover_linked_asset_paths(safe_wiki, role_slug, exp_fm)
    ]

    source_char_breakdown: dict[str, int] = {
        wiki_rel_path: sum(len(p.verbatim_text) for p in [*context_passages, *achievement_passages])
    }
    for asset in linked_assets:
        source_char_breakdown[asset.source_ref] = sum(len(p.verbatim_text) for p in asset.passages)
    total_chars = sum(source_char_breakdown.values())
    total_passages = len(context_passages) + len(achievement_passages) + sum(len(a.passages) for a in linked_assets)

    scope_raw = fm_dict.get("scope")
    scope_dict = dict(scope_raw) if isinstance(scope_raw, dict) else {}
    skills_raw = fm_dict.get("skills")
    skills_list = [str(s).strip() for s in skills_raw if str(s).strip()] if isinstance(skills_raw, list) else []

    return RoleAssessmentInputBundle(
        role_slug=role_slug,
        role_title=exp_fm.title,
        organization=exp_fm.organization,
        location=exp_fm.location or None,
        dates_display=dates_display,
        start_date=eff_dates.start or None,
        end_date=eff_dates.end or None,
        employment_type=exp_fm.employment_type,
        scope=scope_dict,
        skills=skills_list,
        role_source_ref=wiki_rel_path,
        role_snapshot_rel_path=f"inputs/sources/{wiki_rel_path}",
        role_file_sha256=sha256_text(raw_text),
        role_sources=list(exp_fm.sources),
        context_passages=context_passages,
        achievement_passages=achievement_passages,
        linked_assets=linked_assets,
        excluded_narrative_sections=excluded_narratives,
        total_passages=total_passages,
        total_chars=total_chars,
        estimated_tokens=max(1, total_chars // 4) if total_chars else 0,
        source_char_breakdown=source_char_breakdown,
    )


def copy_bundle_source_snapshots(
    wiki_dir: Path,
    bundle: RoleAssessmentInputBundle,
    run_dir: Path,
) -> dict[str, str]:
    """Copy the experience and every resolved linked asset verbatim into run_dir/inputs/sources/ and verify spans."""
    safe_wiki = validate_path(wiki_dir)
    safe_run = validate_path(run_dir)
    source_hashes: dict[str, str] = {}

    rel_paths = [bundle.role_source_ref, *(asset.source_ref for asset in bundle.linked_assets)]
    for rel_path in rel_paths:
        src = validate_path(safe_wiki / rel_path)
        dst = validate_path(safe_run / "inputs" / "sources" / rel_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        content = src.read_text(encoding="utf-8")
        dst.write_text(content, encoding="utf-8")
        source_hashes[rel_path] = sha256_text(content)

    for passage in bundle.all_passages():
        resolve_passage_from_snapshot(safe_run, passage)
    return source_hashes
