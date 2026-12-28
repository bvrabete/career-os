"""Regression tests for CV quality gates, auditor calibration, bullet caps, and evidence hygiene."""

from pathlib import Path
import re

import pytest

from generation.asset_retrieval import extract_case_study_evidence_items, retrieve_typed_case_studies
from generation.audit_checks import evaluate_audit_result, run_deterministic_audit_checks
from generation.cv_renderer import (
    parse_and_render_structured_cv,
    render_ats_markdown,
    validate_no_cv_placeholders,
)
from generation.claim_validation import (
    canonicalize_role_metadata,
    validate_compression_manifest,
    validate_cv_bullet_evidence,
)
from generation.evidence_mapping import (
    build_role_catalog,
    extract_candidate_evidence_items,
    parse_experience_entry_to_dict,
)
from generation.formatting import _extract_compressed_summary
from generation.grouping import _is_anchor_tenure, _is_old_role
from generation.retrieval import retrieve_and_score_projects
from generation.selection_nodes import _build_tailored_long_draft
from generation.state import RegionalStrategy
from schemas.cv_models import ContactHeader, CVRoleEntry, StructuredCVDocument

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_auditor_prompt_has_no_hardcoded_rubber_stamp_scores() -> None:
    """Ensure auditor.txt never hardcodes example scores like 45/27/18/90 or '\"pass\": true'."""
    auditor_prompt = (REPO_ROOT / "src" / "prompts" / "cv_gen" / "auditor.txt").read_text(encoding="utf-8")
    assert '"score": 45' not in auditor_prompt
    assert '"score": 27' not in auditor_prompt
    assert '"score": 18' not in auditor_prompt
    assert '"total_score": 90' not in auditor_prompt
    assert '"pass": true,' not in auditor_prompt
    assert "CAREER-STREAM CALIBRATION" in auditor_prompt


def test_drafter_prompt_enforces_career_stream_and_role_bullet_caps() -> None:
    """Ensure drafter_system.txt includes canonical career-stream framing and hard per-role bullet caps."""
    drafter_prompt = (REPO_ROOT / "src" / "prompts" / "cv_gen" / "drafter_system.txt").read_text(encoding="utf-8")
    assert "HARD PER-ROLE BULLET CAPS" in drafter_prompt
    assert "professional_ic" in drafter_prompt
    assert "people_management" in drafter_prompt
    assert "executive" in drafter_prompt
    assert "operations_support" in drafter_prompt


@pytest.mark.parametrize(
    "bad_text",
    [
        "# [Your Full Name]\nEmail: test@domain.com",
        "# Jane Doe\nEmail: your.email@example.com",
        "# Jane Doe\nPhone: +1 555-1234",
        "# Jane Doe\n*University of [Your University]*",
        "# Jane Doe\nFeel free to customize the details as needed.",
    ],
)
def test_placeholder_gate_rejects_template_and_chatbot_leaks(bad_text: str) -> None:
    """Fail fast whenever template placeholders or chatbot commentary leak into generated CV output."""
    with pytest.raises(ValueError, match="forbidden template placeholder"):
        validate_no_cv_placeholders(bad_text)

    with pytest.raises(ValueError, match="forbidden template placeholder"):
        parse_and_render_structured_cv(bad_text)


def test_structured_parser_preserves_all_role_bullets() -> None:
    """The parser must not silently discard evidence to meet a role bullet cap."""
    cv = StructuredCVDocument(
        contact=ContactHeader(full_name="Jane Doe", email="jane@example.org"),
        professional_summary="Summary.",
        experience_roles=[
            CVRoleEntry(
                title="Principal Engineer",
                organization="Acme",
                dates_display="2024 - Present",
                bullets=[f"Achievement {i}" for i in range(15)],
            ),
            CVRoleEntry(
                title="Staff Engineer",
                organization="Beta",
                dates_display="2020 - 2024",
                bullets=[f"Achievement {i}" for i in range(10)],
            ),
        ],
        earlier_career_roles=[
            CVRoleEntry(
                title="Software Engineer",
                organization="Gamma",
                dates_display="2010 - 2015",
                bullets=[f"Early achievement {i}" for i in range(5)],
            ),
        ],
    )
    structured, _ = parse_and_render_structured_cv(cv.model_dump_json(), max_pages=1)
    assert len(structured["experience_roles"][0]["bullets"]) == 15
    assert len(structured["experience_roles"][1]["bullets"]) == 10
    assert len(structured["earlier_career_roles"][0]["bullets"]) == 5


def test_structured_parser_rejects_markdown_fallback() -> None:
    """Markdown-only output cannot continue through the structured generation pipeline."""
    with pytest.raises(ValueError):
        parse_and_render_structured_cv("# Candidate\n\n## Work Experience\n")


def test_evidence_ids_are_stable_and_retain_source_metadata() -> None:
    """Evidence identifiers remain stable for the same source claim and include page-level provenance."""
    experience = {
        "title": "Principal Engineer",
        "source_ref": "acme-principal",
        "source_files": ["performance-review.pdf"],
        "achievements": ["Reduced API latency by 45% across 12 services."],
    }
    first = extract_candidate_evidence_items(experiences_raw=[experience])[0]
    second = extract_candidate_evidence_items(experiences_raw=[experience])[0]
    assert first.id == second.id
    assert first.source_ref == "wiki/experiences/acme-principal#achievement-1"
    assert first.source_files == ["performance-review.pdf"]


def test_cv_bullet_evidence_requires_aligned_known_ids() -> None:
    """Every role bullet must map one-to-one to selected evidence identifiers."""
    cv = StructuredCVDocument(
        experience_roles=[
            CVRoleEntry(
                title="Engineer",
                bullets=["Reduced latency."],
                bullet_evidence_ids=[["ev_abc"]],
            )
        ]
    )
    validate_cv_bullet_evidence(cv, {"ev_abc"})
    with pytest.raises(ValueError, match="unavailable evidence IDs"):
        validate_cv_bullet_evidence(cv, set())


def test_role_metadata_is_restored_from_cited_canonical_experience() -> None:
    """Generated role titles and employer fields are replaced from cited source metadata."""
    cv = StructuredCVDocument(
        experience_roles=[
            CVRoleEntry(
                title="Software Engineer",
                organization="Invented Employer",
                location="Unknown",
                dates_display="Unknown",
                bullets=["Improved service reliability."],
                bullet_evidence_ids=[["ev_recovery"]],
            )
        ]
    )
    selected_evidence = [
        {
            "id": "ev_recovery",
            "source_ref": "wiki/experiences/platform-reliability-engineer#achievement-1",
            "source_type": "experience",
        }
    ]
    role_catalog = {
        "platform-reliability-engineer": {
            "title": "Platform Reliability Engineer",
            "organization": "Aster Loomworks",
            "location": "Dublin, Ireland",
            "dates_display": "2020-01 - Present",
            "employment_type": "Permanent",
        }
    }

    corrected = canonicalize_role_metadata(cv, selected_evidence, role_catalog)

    role = corrected.experience_roles[0]
    assert role.title == "Platform Reliability Engineer"
    assert role.organization == "Aster Loomworks"
    assert role.location == "Dublin, Ireland"
    assert role.dates_display == "2020-01 - Present"


def test_role_metadata_rejects_mixed_source_roles() -> None:
    """A model cannot merge evidence from distinct canonical roles into one output role."""
    cv = StructuredCVDocument(
        experience_roles=[
            CVRoleEntry(
                title="Engineer",
                bullets=["Built one system.", "Built another system."],
                bullet_evidence_ids=[["ev_a"], ["ev_b"]],
            )
        ]
    )
    selected_evidence = [
        {"id": "ev_a", "source_ref": "wiki/experiences/role-a#achievement-1"},
        {"id": "ev_b", "source_ref": "wiki/experiences/role-b#achievement-1"},
    ]

    with pytest.raises(ValueError, match="multiple source roles"):
        canonicalize_role_metadata(cv, selected_evidence, {})


def test_compression_rejects_ambiguous_duplicate_claims() -> None:
    """Identical claims from distinct sources must not have their evidence silently merged."""
    roles = [
        CVRoleEntry(title="Engineer", organization=org, bullets=["Improved reliability."],
                    bullet_evidence_ids=[[evidence]])
        for org, evidence in [("First", "ev_a"), ("Second", "ev_b")]
    ]
    before = StructuredCVDocument(experience_roles=roles)
    after = StructuredCVDocument(experience_roles=roles, compression_manifest=[
        {"action": "retained", "original_claims": ["Improved reliability."],
         "resulting_claim": "Improved reliability.", "evidence_ids": ["ev_a", "ev_b"]},
        {"action": "retained", "original_claims": ["Improved reliability."],
         "resulting_claim": "Improved reliability.", "evidence_ids": ["ev_a", "ev_b"]},
    ])
    with pytest.raises(ValueError, match="ambiguous duplicate"):
        validate_compression_manifest(before, after)


def test_compression_manifest_accounts_for_removed_claims() -> None:
    """Compression omissions remain reviewable and require an explicit reason."""
    before = StructuredCVDocument(
        experience_roles=[CVRoleEntry(title="Engineer", bullets=["Built a billing platform."])]
    )
    after = StructuredCVDocument(
        compression_manifest=[
            {
                "action": "omitted",
                "original_claims": ["Built a billing platform."],
                "reason": "Lower relevance to the target role.",
            }
        ]
    )
    validate_compression_manifest(before, after)


def test_compression_manifest_rejects_lost_evidence_references() -> None:
    """Retained claims cannot lose the evidence IDs they had before compression."""
    before = StructuredCVDocument(
        experience_roles=[
            CVRoleEntry(
                title="Engineer",
                bullets=["Built a billing platform."],
                bullet_evidence_ids=[["ev_billing"]],
            )
        ]
    )
    after = StructuredCVDocument(
        experience_roles=[CVRoleEntry(title="Engineer", bullets=["Built a billing platform."])],
        compression_manifest=[
            {
                "action": "retained",
                "original_claims": ["Built a billing platform."],
                "resulting_claim": "Built a billing platform.",
                "evidence_ids": ["ev_billing"],
            }
        ],
    )
    with pytest.raises(ValueError, match="resulting claim"):
        validate_compression_manifest(before, after)


def test_parse_experience_entry_strips_case_study_links_and_keeps_metadata() -> None:
    """Case-study index links must never be extracted as achievement bullets; metadata must be preserved."""
    raw_entry = """--- CAREER ENTRY: acme-principal.md | SEMANTIC RELEVANCE SCORE: 88 ---
---
title: Principal Engineer
organization: "[[acme-corp]]"
location: Amsterdam, Netherlands
dates:
  start: "2024-04"
  end: "Present"
---
## Achievements
- Reduced p99 API latency by 45% across 12 Go microservices.

## Key Case Studies Referenced
- [[case-studies/acme-queue-processor]] — Containerized background worker for event replay.
- case-studies/acme-gateway — Zero-trust API gateway rollout.
--- END CAREER ENTRY ---
"""
    parsed = parse_experience_entry_to_dict(raw_entry)
    assert parsed["organization"] == "Acme Corp"
    assert parsed["location"] == "Amsterdam, Netherlands"
    assert parsed["dates_display"] == "2024-04 - Present"
    assert len(parsed["achievements"]) == 1
    assert "p99 API latency" in parsed["achievements"][0]
    assert not any("case-studies/" in b for b in parsed["achievements"])


def test_extract_compressed_summary_cleans_json_array_and_broken_bold_prefix() -> None:
    """Verify _extract_compressed_summary unwraps list JSON and strips malformed 'Role**:' prefixes."""
    raw_json_list = '{\n "summary": [\n "- Built Linux network bonding stack in C."\n ]\n}'
    assert _extract_compressed_summary(raw_json_list) == "Built Linux network bonding stack in C."

    broken_bold = "Senior Software Solutions Engineer**: Led InfiniBand and RDMA kernel integration."
    assert _extract_compressed_summary(broken_bold) == "Led InfiniBand and RDMA kernel integration."


def test_retrieve_and_score_projects_respects_cv_exclude_frontmatter(tmp_path: Path) -> None:
    """Projects marked with 'cv_exclude: true' in YAML frontmatter must be excluded from CV retrieval."""
    projects_dir = tmp_path / "wiki" / "projects"
    projects_dir.mkdir(parents=True)

    (projects_dir / "hidden-tool.md").write_text(
        "---\ntitle: Internal Resume Bot\ncv_exclude: true\nproject_nature: open_source\n---\n"
        "Automated Python LangGraph resume generator.\n",
        encoding="utf-8",
    )
    (projects_dir / "visible-project.md").write_text(
        "---\ntitle: Distributed Cache\nproject_nature: open_source\n---\nHigh-throughput Python distributed cache.\n",
        encoding="utf-8",
    )

    results = retrieve_and_score_projects(tmp_path, keywords=["Python", "LangGraph"], retrieved_exp_slugs=[])
    combined = "\n".join(results)
    assert "visible-project.md" in combined
    assert "hidden-tool.md" not in combined


def test_auditor_rejects_low_recomputed_score_even_when_llm_claims_pass() -> None:
    """Python must override LLM pass=true when recomputed sub-scores total < 75."""
    llm_json = """{
      "pass": true,
      "ats_score": {
        "skills_match": {"score": 30, "max": 50, "justification": "Partial match"},
        "outcomes_impact": {"score": 15, "max": 30, "justification": "Weak metrics"},
        "domain_context": {"score": 10, "max": 20, "justification": "Misaligned"},
        "total_score": 90
      },
      "rewrite_checklist": []
    }"""
    valid_cv = "# Jane Doe\n\n## Work Experience\n### Senior Engineer\n**Acme** | 2022 - Present\n- Built APIs.\n"
    passed, score, checklist, stored = evaluate_audit_result(llm_json, valid_cv, max_pages=2)
    assert passed is False
    assert score["total_score"] == 55
    assert any("below the minimum pass threshold" in item for item in checklist)
    assert stored.startswith("REWRITE REQUIRED:")


def test_auditor_never_treats_not_pass_substring_as_pass() -> None:
    """Non-JSON text containing 'does NOT PASS' must NEVER evaluate as passing."""
    valid_cv = "# Jane Doe\n\n## Work Experience\n### Senior Engineer\n**Acme** | 2022 - Present\n- Built APIs.\n"
    passed, _score, _checklist, stored = evaluate_audit_result("This CV does NOT PASS review.", valid_cv)
    assert passed is False
    assert stored == "This CV does NOT PASS review."


def test_deterministic_audit_catches_role_bullet_overflow_and_pipe_tables() -> None:
    """Deterministic pre-audit catches >6 bullets on Role 1 and stray Markdown pipe tables."""
    bloated_cv = (
        "# Jane Doe\n\n## Key Skills\n| Skill | Level |\n| :--- | :--- |\n| Python | Expert |\n\n"
        "## Work Experience\n### Principal Engineer\n**Acme** | 2023 - Present\n"
        + "\n".join(f"- Delivered impact item {i}." for i in range(9))
    )
    issues = run_deterministic_audit_checks(bloated_cv, max_pages=3)
    assert any("pipe table" in item.lower() for item in issues)
    assert any("has 9 bullets (max 6" in item for item in issues)


def test_deterministic_audit_catches_banned_ai_cliches() -> None:
    """Deterministic pre-audit catches banned AI cliches like 'Spearheaded' and 'Proven track record'."""
    cliche_cv = (
        "# Jane Doe\n\n## Professional Summary\nProven track record of cloud delivery.\n\n"
        "## Work Experience\n### Principal Engineer\n**Acme** | 2023 - Present\n"
        "- Spearheaded Kubernetes migration across 10 teams.\n"
    )
    issues = run_deterministic_audit_checks(cliche_cv, max_pages=2)
    assert any("Spearheaded" in item and "Proven track record" in item for item in issues)


def test_strategy_driven_earlier_career_render_modes() -> None:
    """Verify earlier_career_policy render modes: omit, relevant_only, compact_bullets, compact_h3."""
    cv = StructuredCVDocument(
        contact=ContactHeader(full_name="Jane Doe", email="jane@example.org"),
        professional_summary="Cloud architect.",
        experience_roles=[
            CVRoleEntry(
                title="Principal Engineer",
                organization="Acme Cloud",
                location="Amsterdam, Netherlands",
                dates_display="2020 - Present",
                bullets=["Architected multi-region platform."],
            )
        ],
        earlier_career_roles=[
            CVRoleEntry(
                title="Software Engineer",
                organization="Legacy Corp",
                location="Berlin, Germany",
                dates_display="2002 - 2006",
                bullets=["Built real-time imaging pipeline."],
                technologies=["C++", "Visual SourceSafe"],
            )
        ],
    )

    md_omit = render_ats_markdown(cv, earlier_career_mode="omit")
    assert "Legacy Corp" not in md_omit

    md_rel = render_ats_markdown(cv, earlier_career_mode="relevant_only")
    assert "Legacy Corp" not in md_rel

    md_bullets = render_ats_markdown(cv, earlier_career_mode="compact_bullets")
    assert "## Earlier Career" in md_bullets
    assert (
        "- **Software Engineer** | **Legacy Corp** | Berlin, Germany | 2002 - 2006: Built real-time imaging pipeline."
        in md_bullets
    )
    assert "Visual SourceSafe" not in md_bullets

    md_h3 = render_ats_markdown(cv, earlier_career_mode="compact_h3")
    assert "## Earlier Career" not in md_h3
    assert "### Software Engineer\n**Legacy Corp** | Berlin, Germany | 2002 - 2006" in md_h3
    assert "Visual SourceSafe" not in md_h3


def test_anchor_tenure_protects_five_plus_year_role_and_regional_strategy_parses_policy() -> None:
    """Verify >=5-year high-relevance tenures within 15y cutoff are protected as Anchor Tenures and YAML policy parses."""
    anchor_fm = {"dates": {"start": "2007-09", "end": "2017-07"}}
    assert _is_anchor_tenure(anchor_fm, score=80, min_years=5.0, cutoff_years=15) is True
    assert _is_old_role(anchor_fm, score=80, cutoff_years=15, anchor_min_years=5.0) is False

    old_short_fm = {"dates": {"start": "2001-01", "end": "2002-12"}}
    assert _is_anchor_tenure(old_short_fm, score=80, min_years=5.0, cutoff_years=15) is False
    assert _is_old_role(old_short_fm, score=80, cutoff_years=15, anchor_min_years=5.0) is True

    strat = RegionalStrategy.from_markdown(
        "---\n"
        "type: strategy-location\n"
        "max_pages: 3\n"
        "earlier_career_policy:\n"
        "  cutoff_years_since_end: 15\n"
        "  anchor_tenure_min_years: 5\n"
        "  render_mode: compact_h3\n"
        "---\n# Germany\n"
    )
    assert strat.earlier_career_policy.render_mode == "compact_h3"
    assert strat.earlier_career_policy.cutoff_years_since_end == 15
    assert strat.earlier_career_policy.anchor_tenure_min_years == 5.0


def test_reconcile_earlier_career_promotes_recent_roles_deterministically() -> None:
    """Recent roles (<15y since end) misplaced in earlier_career_roles must be promoted back to Work Experience."""
    cv = StructuredCVDocument(
        contact=ContactHeader(full_name="Jane Doe", email="jane@example.org"),
        professional_summary="Cloud leader.",
        experience_roles=[
            CVRoleEntry(
                title="Senior Manager",
                organization="Virgin Media",
                location="Limerick, Ireland",
                dates_display="Apr 2024 - Present",
                bullets=["Led platform modernization."],
            ),
            CVRoleEntry(
                title="Co-Founder & CTO",
                organization="Allwayswithyou",
                location="Ireland",
                dates_display="May 2018 - Feb 2019",
                bullets=["Built IoT platform."],
            ),
        ],
        earlier_career_roles=[
            CVRoleEntry(
                title="Cloud Leader",
                organization="Ei Electronics",
                location="Shannon, Ireland",
                dates_display="May 2020 - Nov 2021",
                bullets=["Migrated monolith to AWS microservices."],
            ),
            CVRoleEntry(
                title="Software Architect",
                organization="DALSA",
                location="Waterloo, Canada",
                dates_display="Nov 2002 - Jan 2007",
                bullets=["Built 4K camera software."],
            ),
        ],
    )
    md = render_ats_markdown(cv, earlier_career_mode="compact_bullets", cutoff_years=15)
    # Ei Electronics (2020-2021) promoted into ## Work Experience between Virgin Media and Allwayswithyou
    assert "### Cloud Leader\n**Ei Electronics** | Shannon, Ireland | May 2020 - Nov 2021" in md
    assert md.index("Virgin Media") < md.index("Ei Electronics") < md.index("Allwayswithyou")
    # DALSA (2002-2007) stays in ## Earlier Career
    assert "## Earlier Career\n- **Software Architect** | **DALSA**" in md


def test_heading_dedupe_regex_preserves_valid_h2_and_h3() -> None:
    """Verify generate_cv's duplicate-heading cleanup never strips # from valid ## or ### headings."""
    sample = "# Jane Doe\n\n## Work Experience\n### Senior Engineer\n## ## Duplicate Heading\n"
    cleaned = re.sub(r"^(#{1,6})\s+#{1,6}\s+", r"\1 ", sample, flags=re.MULTILINE)
    assert "# Jane Doe\n" in cleaned
    assert "## Work Experience\n" in cleaned
    assert "### Senior Engineer\n" in cleaned
    assert "## Duplicate Heading\n" in cleaned


def test_deterministic_audit_catches_mangled_zero_run_currency() -> None:
    """Deterministic pre-audit catches corrupted currency strings like '0000000' or '000,000'."""
    bad_cv = "# Jane Doe\n\n## Work Experience\n### Manager\n**Acme** | 2024 - Present\n- Secured 0000000 funding.\n"
    issues = run_deterministic_audit_checks(bad_cv, max_pages=2)
    assert any("Mangled numeric/currency" in item for item in issues)


def test_cv_role_entry_coerce_bullets_preserves_bold_prefixes() -> None:
    """List-marker stripping must never strip opening '**' from bold prefixes."""
    entry = CVRoleEntry(
        title="Staff Engineer",
        bullets=[
            "- **`address-delta` (`CronJob`):** Cut runtime from 90m to 3m.",
            "**C# / .NET 8:** Audited 46 Web APIs and reduced latency by 80%.",
        ],
    )
    assert entry.bullets[0].startswith("**`address-delta`")
    assert entry.bullets[1].startswith("**C# / .NET 8:**")


def test_parse_experience_excludes_context_timeline_bullets() -> None:
    """## Context timeline summaries must not leak into extracted achievement bullets."""
    raw = """---
title: "Platform Architect at Example Corp"
organization: "[[example-corp]]"
start: 2010-01-01
end: 2017-01-01
---

## Context
- **2013-2017 - Platform Architect:** Overview of sub-period responsibilities.

---

### Retail & IoT Platform Architecture
- Designed edge telemetry reducing cellular bandwidth by 40%.
"""
    parsed = parse_experience_entry_to_dict(raw)
    assert parsed["achievements"] == ["Designed edge telemetry reducing cellular bandwidth by 40%."]


def test_typed_case_studies_retrieve_all_linked_and_attach_to_parent_role(tmp_path: Path) -> None:
    """All experience-linked case studies are retrieved untrimmed and attached to their parent role."""
    cs_dir = tmp_path / "wiki" / "case-studies"
    cs_dir.mkdir(parents=True)
    for idx in range(6):
        (cs_dir / f"vm-cs-{idx}.md").write_text(
            f"---\ntitle: Case Study {idx}\nrelated_experience: '[[virgin-media-role]]'\n---\n\n"
            f"## Quantified Impact & Results\n- Delivered measurable improvement {idx} across 50 services.\n",
            encoding="utf-8",
        )

    records = retrieve_typed_case_studies(tmp_path, keywords=["unrelated"], retrieved_exp_slugs=["virgin-media-role"])
    assert len(records) == 6
    items = extract_case_study_evidence_items([r.model_dump() for r in records])
    assert len(items) == 6
    assert all(item.parent_role_slug == "virgin-media-role" for item in items)

    long_draft = _build_tailored_long_draft(
        {
            "typed_experiences": [
                {
                    "slug": "virgin-media-role",
                    "title": "EM",
                    "organization": "Virgin Media",
                    "dates_display": "2024 - Present",
                    "source_ref": "wiki/experiences/virgin-media-role",
                }
            ]
        },
        items[:2],
    )
    assert len(long_draft["synthesized_roles"]) == 1
    assert long_draft["synthesized_roles"][0]["role_slug"] == "virgin-media-role"
    assert long_draft["synthesized_roles"][0]["title"] == "EM"
    assert len(long_draft["synthesized_roles"][0]["bullets"]) == 2

    cv = StructuredCVDocument(
        experience_roles=[
            CVRoleEntry(
                title="EM",
                organization="Virgin Media",
                dates_display="2024 - Present",
                bullets=[items[0].text],
                bullet_evidence_ids=[[items[0].id]],
            )
        ]
    )
    catalog = build_role_catalog(
        [{"slug": "virgin-media-role", "title": "EM", "organization": "Virgin Media", "dates_display": "2024 - Present", "source_ref": "wiki/experiences/virgin-media-role"}]
    )
    canonical = canonicalize_role_metadata(cv, [items[0].model_dump()], catalog)
    assert canonical.experience_roles[0].title == "EM"


def test_case_study_strips_status_tags_and_patents_use_compact_word_budget() -> None:
    """Case-study extraction strips wiki status tags, and patents/publications use 1-line budget weights."""
    cs_items = extract_case_study_evidence_items(
        [
            {
                "slug": "ai-sdlc",
                "title": "AI-SDLC",
                "related_experience": "virgin-media",
                "impact_points": [
                    "**Organisational Standardisation (`[Delivered / In Progress]`):** Formally adopted `vmie-ai-sdlc`."
                ],
            }
        ]
    )
    assert len(cs_items) == 1
    assert "[Delivered / In Progress]" not in cs_items[0].text

    long_abstract = " ".join(["word"] * 180)
    pat_items = extract_candidate_evidence_items(
        patents_raw=[{"title": "US-9990309-B2", "abstract": long_abstract}]
    )
    assert len(pat_items) == 1
    assert pat_items[0].estimated_words == 20
