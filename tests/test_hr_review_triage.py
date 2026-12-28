"""Offline unit and contract tests for tools.hr_review_triage."""

from datetime import date, timedelta
import json
from pathlib import Path
from typing import Any

import pytest

from tools.hr_review_triage import (
    build_triage_report,
    classify_finding,
    discover_dossier_reviews,
    render_triage_markdown,
    run_hr_review_triage,
)


def _write_wiki_experience(wiki_root: Path, slug: str, title: str, org: str) -> None:
    exp_dir = wiki_root / "wiki" / "experiences"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / f"{slug}.md").write_text(
        f"---\ntype: experience\ntitle: \"{title}\"\norganization: \"[[{org.lower().replace(' ', '-')}]]\"\n---\n",
        encoding="utf-8",
    )


def _write_dossier(
    wiki_root: Path,
    company: str,
    folder: str,
    *,
    hr_review_payload: dict[str, Any] | None = None,
    scorecard_payload: dict[str, Any] | None = None,
) -> Path:
    dossier = wiki_root / "applications" / company / folder
    dossier.mkdir(parents=True, exist_ok=True)
    if hr_review_payload is not None:
        (dossier / "hr_review.md").write_text(
            f"# HR / ATS Review\n\n```json\n{json.dumps(hr_review_payload, indent=2)}\n```\n",
            encoding="utf-8",
        )
    if scorecard_payload is not None:
        (dossier / "audit-scorecard.json").write_text(
            json.dumps(scorecard_payload, indent=2),
            encoding="utf-8",
        )
    return dossier


def test_discover_dossier_reviews_filters_by_days_and_prefers_hr_review(tmp_path: Path) -> None:
    today = date.today()
    recent_folder = f"{(today - timedelta(days=5)).isoformat()}-head-eng"
    old_folder = f"{(today - timedelta(days=60)).isoformat()}-staff-eng"

    _write_dossier(
        tmp_path,
        "acme",
        recent_folder,
        hr_review_payload={
            "pass": False,
            "ats_score": {"total_score": 81},
            "rewrite_checklist": ["Reorder Work Experience by start date."],
        },
        scorecard_payload={
            "skills_match": {"score": 40, "max": 50, "justification": "Scorecard fallback."},
            "total_score": 78,
        },
    )
    _write_dossier(
        tmp_path,
        "beta",
        old_folder,
        scorecard_payload={
            "skills_match": {"score": 42, "max": 50, "justification": "Old scorecard."},
            "total_score": 80,
        },
    )

    recent_only = discover_dossier_reviews(tmp_path, days=30)
    assert len(recent_only) == 1
    assert recent_only[0][0] == "acme"
    assert recent_only[0][3].name == "hr_review.md"

    all_reviews = discover_dossier_reviews(tmp_path, days=None)
    assert len(all_reviews) == 2


def test_classify_finding_distinguishes_wiki_code_and_jd_gap() -> None:
    cat1, sub1, _ = classify_finding("Replace 'Spearheaded' in the Ei Electronics bullet with 'Led'.")
    assert cat1 == "wiki_content"
    assert sub1 == "banned_voice_in_wiki"

    cat2, sub2, _ = classify_finding(
        "The experience section is not in reverse-chronological order by start date."
    )
    assert cat2 == "code_pipeline"
    assert sub2 == "role_sort_order"

    cat3, sub3, _ = classify_finding("Direct shipping or logistics experience is not established.")
    assert cat3 == "jd_gap"
    assert sub3 == "unverified_jd_requirement"


def test_build_triage_report_attributes_roles_and_writes_markdown(tmp_path: Path) -> None:
    today = date.today().isoformat()
    _write_wiki_experience(tmp_path, "2020-ei-electronics", "Cloud Leader", "Ei Electronics")
    _write_wiki_experience(tmp_path, "2024-virgin-media", "Senior Engineering Manager", "Virgin Media")

    _write_dossier(
        tmp_path,
        "zineps",
        f"{today}-head-of-engineering",
        hr_review_payload={
            "pass": False,
            "ats_score": {
                "skills_match": {"score": 40, "max": 50, "justification": "Omits verified C#."},
                "outcomes_impact": {
                    "score": 23,
                    "max": 30,
                    "justification": "Several bullets pack in too many metrics at Virgin Media.",
                },
                "domain_context": {
                    "score": 15,
                    "max": 20,
                    "justification": "Direct logistics experience is not established.",
                },
                "total_score": 78,
            },
            "rewrite_checklist": [
                "Replace 'Spearheaded' in the Ei Electronics bullet with 'Led'.",
                "At Ei Electronics, add the source-backed hands-on Python and .NET contribution.",
                "Reorder Work Experience by start date.",
            ],
        },
    )

    report = build_triage_report(tmp_path, days=30)
    assert report.reviews_parsed == 1
    assert any(t.wiki_file.endswith("2020-ei-electronics.md") for t in report.role_rewrite_targets)
    assert any(t.wiki_file.endswith("2024-virgin-media.md") for t in report.role_rewrite_targets)
    assert len(report.code_pipeline_issues) >= 1
    assert len(report.jd_gaps) >= 1
    assert len(report.kb_ingest_recommendations) >= 1

    out_path = tmp_path / "applications" / "hr-review-triage-report.md"
    rendered = render_triage_markdown(report)
    assert "## Roles Requiring Wiki Rewrites" in rendered
    assert "wiki/experiences/2020-ei-electronics.md" in rendered
    assert "## Recommendations for `kb-ingest`" in rendered

    written = run_hr_review_triage(tmp_path, days=30, out_path=out_path)
    assert written == out_path
    assert out_path.exists()


def test_run_hr_review_triage_llm_fails_fast_on_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    today = date.today().isoformat()
    _write_dossier(
        tmp_path,
        "acme",
        f"{today}-lead",
        hr_review_payload={
            "pass": False,
            "ats_score": {"total_score": 76},
            "rewrite_checklist": ["Improve clarity of Virgin Media bullets."],
        },
    )
    monkeypatch.setattr(
        "tools.hr_review_triage.get_model_for_step",
        lambda *_, **__: (_ for _ in ()).throw(RuntimeError("model unavailable")),
    )

    with pytest.raises(RuntimeError, match="model unavailable"):
        run_hr_review_triage(tmp_path, days=30, use_llm=True)


def test_run_hr_review_triage_llm_refines_classifications(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    today = date.today().isoformat()
    _write_wiki_experience(tmp_path, "2024-virgin-media", "Senior Engineering Manager", "Virgin Media")
    _write_dossier(
        tmp_path,
        "acme",
        f"{today}-lead",
        hr_review_payload={
            "pass": False,
            "ats_score": {"total_score": 76},
            "rewrite_checklist": ["Improve clarity of Virgin Media bullets."],
        },
    )

    class _FakeLLM:
        def with_structured_output(self, schema: type[Any], **_kwargs: Any) -> Any:
            payload = json.dumps(
                {
                    "classifications": [
                        {
                            "index": 0,
                            "category": "wiki_content",
                            "sub_type": "vague_or_verbose_bullet",
                            "recommended_action": "Rewrite Virgin Media bullets with concrete coding ownership.",
                        }
                    ],
                    "kb_ingest_recommendations": ["Require concrete coding ownership in Virgin Media wiki."],
                }
            )
            return type("_Structured", (), {"invoke": lambda _self, _msgs: schema.model_validate_json(payload)})()

    monkeypatch.setattr("tools.hr_review_triage.get_model_for_step", lambda *_, **__: _FakeLLM())
    out = run_hr_review_triage(tmp_path, days=30, use_llm=True)
    text = out.read_text(encoding="utf-8")
    assert "Rewrite Virgin Media bullets with concrete coding ownership." in text
    assert "Require concrete coding ownership in Virgin Media wiki." in text
