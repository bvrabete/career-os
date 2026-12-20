"""Unit tests for the multi-config / multi-model CV benchmark tool (`tools.cv_bench`)."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage

from tools.cv_bench import (
    evaluate_draft_metrics,
    render_benchmark_report,
    run_blind_pairwise_judge,
)


def test_evaluate_draft_metrics_scores_workday_ascii_and_keywords() -> None:
    """Verify deterministic Layer 1 metrics compute Workday parse rate, ASCII purity, and JD keyword coverage."""
    clean_cv = (
        "# Jane Doe\n"
        "Amsterdam, Netherlands | jane@example.org\n\n"
        "## Professional Summary\n"
        "Principal distributed systems engineer specializing in Go, Kubernetes, and Kafka.\n\n"
        "## Work Experience\n"
        "### Principal Software Engineer\n"
        "**Acme Cloud** | Amsterdam, Netherlands | Apr 2024 - Present\n\n"
        "- Architected multi-tenant Go microservices on Kubernetes.\n"
        "- Reduced p99 Kafka consumer latency by 42%.\n"
    )
    metrics = evaluate_draft_metrics(
        config_label="config.gemini",
        draft_md=clean_cv,
        primary_keywords=["Go", "Kubernetes", "Kafka", "Terraform"],
        max_pages=2,
        elapsed_seconds=12.345,
        audit_scorecard={"total_score": 88},
    )
    assert metrics["config"] == "config.gemini"
    assert metrics["elapsed_seconds"] == 12.35
    assert metrics["role_count"] == 1
    assert metrics["workday_parse_rate_pct"] == 100.0
    assert metrics["pure_ascii"] is True
    assert metrics["deterministic_issue_count"] == 0
    assert metrics["jd_keyword_coverage_pct"] == 75.0
    assert metrics["auditor_score"] == 88


def test_run_blind_pairwise_judge_agrees_across_swapped_order(tmp_path: Path) -> None:
    """Verify swap-order blind judge declares a winner when Order 1 (A) and swapped Order 2 (B) agree."""
    judge_cfg = tmp_path / "judge.yaml"
    judge_cfg.write_text("STEPS:\n  AUDIT:\n    TYPE: openai\n    MODEL_NAME: gpt-4.1\n", encoding="utf-8")

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        AIMessage(content='{"winner": "A", "rationale": "Stronger IC framing.", "key_differences": ["Better metrics"]}'),
        AIMessage(content='{"winner": "B", "rationale": "Still stronger when swapped.", "key_differences": ["Better metrics"]}'),
    ]

    with patch("tools.cv_bench.get_model_for_step", return_value=mock_llm):
        verdicts = run_blind_pairwise_judge(
            jd_text="Senior Go Engineer",
            drafts_by_config={"config.gemini": "# Draft Gemini", "config.openai": "# Draft OpenAI"},
            judge_config_path=judge_cfg,
            seed=42,
        )

    assert len(verdicts) == 1
    assert verdicts[0]["winner"] in {"config.gemini", "config.openai"}
    assert verdicts[0]["order_1_winner"] == verdicts[0]["order_2_winner"]
    assert verdicts[0]["rationale"] == "Stronger IC framing."
    # Ensure config names were never leaked into either judge prompt
    for call in mock_llm.invoke.call_args_list:
        sent_prompt = call[0][0][0].content
        assert "config.gemini" not in sent_prompt
        assert "config.openai" not in sent_prompt


def test_run_blind_pairwise_judge_flags_position_bias_as_tie(tmp_path: Path) -> None:
    """Verify swap-order blind judge flags position bias ('A' in both orders) as TIE (position-inconsistent)."""
    judge_cfg = tmp_path / "judge.yaml"
    judge_cfg.write_text("STEPS:\n  AUDIT:\n    TYPE: openai\n    MODEL_NAME: gpt-4.1\n", encoding="utf-8")

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        AIMessage(content='{"winner": "A", "rationale": "Liked first draft.", "key_differences": ["D1"]}'),
        AIMessage(content='{"winner": "A", "rationale": "Liked first draft again.", "key_differences": ["D2"]}'),
    ]

    with patch("tools.cv_bench.get_model_for_step", return_value=mock_llm):
        verdicts = run_blind_pairwise_judge(
            jd_text="Senior Go Engineer",
            drafts_by_config={"config.gemini": "# Draft Gemini", "config.openai": "# Draft OpenAI"},
            judge_config_path=judge_cfg,
            seed=42,
        )

    assert len(verdicts) == 1
    assert verdicts[0]["winner"] == "TIE (position-inconsistent)"
    assert verdicts[0]["order_1_winner"] != verdicts[0]["order_2_winner"]


def test_render_benchmark_report_contains_table_and_verdicts() -> None:
    """Verify rendered Markdown benchmark report includes metrics table and judge verdict section."""
    metrics = [
        {
            "config": "config.gemini",
            "elapsed_seconds": 10.5,
            "word_count": 780,
            "role_count": 4,
            "workday_parse_rate_pct": 100.0,
            "pure_ascii": True,
            "deterministic_issue_count": 0,
            "deterministic_issues": [],
            "jd_keyword_coverage_pct": 90.0,
            "auditor_score": 86,
        }
    ]
    verdicts = [{"pair": "config.gemini vs config.openai", "winner": "config.gemini", "rationale": "Clearer impact.", "key_differences": ["Tighter bullets"]}]
    report = render_benchmark_report("target_jd.txt", metrics, verdicts=verdicts)
    assert "# CareerOS Model Benchmark Report: `target_jd.txt`" in report
    assert "`config.gemini`" in report
    assert "Winner: `config.gemini`" in report
