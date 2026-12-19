"""Red-first tests for Narrative & Reflections exclusion, top-level dates, and typed education/languages."""

from pathlib import Path

from generation.cv_renderer import render_ats_markdown
from generation.drafter import _assemble_cv_from_long_draft
from generation.evidence_mapping import parse_experience_entry_to_dict
from generation.node_helpers import retrieve_typed_education, retrieve_typed_languages
from kb_cleanup import _normalize_single_file_frontmatter
from schemas.cv_models import CVRoleEntry, DraftNarrativeOutput, StructuredCVDocument


def test_parse_experience_entry_excludes_narrative_and_reflections_section() -> None:
    """Narrative & Reflections prose must never be extracted as STAR achievement bullets."""
    entry = (
        "--- CAREER ENTRY: intel.md ---\n"
        "---\n"
        "title: Software Engineering Manager\n"
        "organization: '[[intel-corporation]]'\n"
        "dates:\n"
        "  start: '2021-01-01'\n"
        "  end: Present\n"
        "---\n\n"
        "## Key STAR Achievements\n\n"
        "- Reduced cloud OPEX by 75% via automated idle-instance cleanup.\n\n"
        "## Narrative & Reflections\n\n"
        "- **The Core Challenge:** Building secure cloud-native frameworks.\n"
        "- **My Philosophy:** I prioritize clear, open communication.\n"
        "- **Key Learnings:** Managing 50+ engineers taught me alignment.\n"
        "--- END CAREER ENTRY ---\n"
    )
    parsed = parse_experience_entry_to_dict(entry)
    assert parsed["achievements"] == ["Reduced cloud OPEX by 75% via automated idle-instance cleanup."]


def test_parse_experience_entry_supports_top_level_start_end_dates() -> None:
    """Top-level start/end frontmatter fields must populate dates_display when dates dict is absent."""
    entry = (
        "--- CAREER ENTRY: role.md ---\n"
        "---\n"
        "title: Tech Lead\n"
        "organization: Acme\n"
        "start: '2020-02-01'\n"
        "end: '2023-05-01'\n"
        "---\n"
        "- Built distributed data pipelines.\n"
        "--- END CAREER ENTRY ---\n"
    )
    parsed = parse_experience_entry_to_dict(entry)
    assert parsed["dates_display"] == "2020-02-01 - 2023-05-01"


def test_retrieve_typed_education_and_languages_strip_wikilinks(tmp_path: Path) -> None:
    """Typed education and language loaders must produce clean models without [[wikilinks]]."""
    edu_dir = tmp_path / "wiki" / "education"
    lang_dir = tmp_path / "wiki" / "languages"
    edu_dir.mkdir(parents=True)
    lang_dir.mkdir(parents=True)

    (edu_dir / "mtu.md").write_text(
        "---\n"
        "type: education\n"
        "title: BSc in Computer Science\n"
        "institution: '[[munster-technological-university]]'\n"
        "location: Cork, Ireland\n"
        "status: Completed\n"
        "dates:\n"
        "  start: '1997-09-01'\n"
        "  end: '2001-06-01'\n"
        "---\n",
        encoding="utf-8",
    )
    (lang_dir / "lang-dutch.md").write_text(
        "---\n"
        "type: language\n"
        "title: Dutch\n"
        "proficiency: Conversational\n"
        "cefr: B1\n"
        "---\n",
        encoding="utf-8",
    )

    edu_items = retrieve_typed_education(tmp_path)
    assert len(edu_items) == 1
    assert edu_items[0].degree == "BSc in Computer Science"
    assert edu_items[0].institution == "Munster Technological University"
    assert "[[" not in edu_items[0].institution
    assert edu_items[0].year == "2001"

    lang_items = retrieve_typed_languages(tmp_path)
    assert len(lang_items) == 1
    assert lang_items[0].language == "Dutch"
    assert lang_items[0].proficiency == "Conversational"
    assert lang_items[0].cefr == "B1"


def test_assemble_cv_uses_typed_education_and_languages_over_empty_llm_fields() -> None:
    """Typed education and languages from state must be preserved deterministically in StructuredCVDocument."""
    narrative = DraftNarrativeOutput(professional_summary="Summary.")
    long_draft = {
        "synthesized_roles": [
            {
                "title": "Engineer",
                "organization": "Acme",
                "bullets": [{"text": "Shipped API.", "evidence_ids": ["ev_1"]}],
            }
        ]
    }
    typed_edu = [{"degree": "MSc CS", "institution": "Example University", "location": "NL", "year": "2010"}]
    typed_langs = [{"language": "English", "proficiency": "Fluent", "cefr": "C2"}]

    doc = _assemble_cv_from_long_draft(narrative, long_draft, typed_education=typed_edu, typed_languages=typed_langs)
    assert len(doc.education) == 1
    assert doc.education[0].institution == "Example University"
    assert len(doc.languages) == 1
    assert doc.languages[0].language == "English"


def test_draft_narrative_output_accepts_dict_bullet_phrasings() -> None:
    """DraftNarrativeOutput coerces json_mode dict[evidence_id, text] into list[BulletPhrasing]."""
    parsed = DraftNarrativeOutput.model_validate({
        "professional_summary": "Summary.",
        "bullet_phrasings": {"ev_1": "Cut latency by 40%."},
    })
    assert len(parsed.bullet_phrasings) == 1
    assert parsed.bullet_phrasings[0].evidence_id == "ev_1"
    assert parsed.bullet_phrasings[0].text == "Cut latency by 40%."


def test_render_ats_markdown_sorts_roles_reverse_chronologically_and_formats_iso_dates() -> None:
    """Renderer must sort experience_roles reverse-chronologically and format ISO dates cleanly."""
    cv = StructuredCVDocument(
        experience_roles=[
            CVRoleEntry(
                title="Head of Engineering",
                organization="Everyangle",
                location="Dublin",
                dates_display="2023-09-01 - 2024-03-01",
                employment_type="full_time",
                bullets=["Led 50+ engineers."],
            ),
            CVRoleEntry(
                title="Senior Software Engineer",
                organization="Tecnomen",
                location="Shannon",
                dates_display="2007-01-01 - 2007-09-30",
                employment_type="contract",
                bullets=["Redesigned charging."],
            ),
            CVRoleEntry(
                title="Senior Engineering Manager",
                organization="Virgin Media",
                location="Limerick",
                dates_display="2024-04-01 - Present",
                employment_type="full_time",
                bullets=["Directed modernization."],
            ),
        ]
    )
    rendered = render_ats_markdown(cv)
    vm_idx = rendered.index("Virgin Media")
    ea_idx = rendered.index("Everyangle")
    tec_idx = rendered.index("Tecnomen")
    assert vm_idx < ea_idx < tec_idx
    assert "Apr 2024 - Present" in rendered
    assert "Sep 2023 - Mar 2024" in rendered
    assert "Jan 2007 - Sep 2007" in rendered
    assert "2023 - 09 - 01" not in rendered
    assert "full_time" not in rendered
    assert "| contract" in rendered


def test_employment_type_is_canonicalized_in_mapper_and_kb_cleanup(tmp_path: Path) -> None:
    """Both parse_experience_entry_to_dict and kb_cleanup canonicalize employment_type aliases."""
    parsed = parse_experience_entry_to_dict(
        "--- CAREER ENTRY: role.md ---\n---\ntitle: CTO\nemployment_type: co_founder\n---\n- Built platform.\n"
    )
    assert parsed["employment_type"] == "Startup / Co-Founder"

    md = tmp_path / "role.md"
    md.write_text("---\ntitle: Manager\nemployment_type: full_time\n---\nBody.\n", encoding="utf-8")
    modified, _ = _normalize_single_file_frontmatter(md, dry_run=False)
    assert modified is True
    assert "employment_type: Permanent" in md.read_text(encoding="utf-8")
