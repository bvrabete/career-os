"""Opt-in API-backed semantic regression collection for the fictional profile."""

import json
import os
from pathlib import Path

import pytest
import yaml
from unittest.mock import MagicMock

import kb_config
from evals.semantic_regression import collect_semantic_report, load_run_config
import evals.semantic_regression as semantic_regression
from schemas.config_models import AppConfig
from utils import validate_path


REPO_ROOT = validate_path(Path(__file__).resolve().parents[2])
RUN_CONFIG = validate_path(REPO_ROOT / "evals" / "configs" / "semantic-regression.yaml")
GENERATION_CONFIG = validate_path(REPO_ROOT / "evals" / "configs" / "semantic-generation.yaml")
OLLAMA_RUN_CONFIG = validate_path(REPO_ROOT / "evals" / "configs" / "semantic-regression-ollama.yaml")
OLLAMA_GENERATION_CONFIG = validate_path(REPO_ROOT / "evals" / "configs" / "semantic-generation-ollama.yaml")


def test_semantic_judge_is_configured_without_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    constructor = MagicMock()
    monkeypatch.setattr(semantic_regression, "ChatGoogleGenerativeAI", constructor)
    config = semantic_regression.JudgeConfig(
        provider="gemini", model="configured-model", reasoning_level="medium", temperature=0
    )
    semantic_regression._build_judge(config)
    assert constructor.call_args.kwargs["max_retries"] == 0


def test_semantic_run_configuration_is_pinned_and_separate() -> None:
    """The eval selects exact providers/models independently and defines no generation fallbacks."""
    run_config = load_run_config(RUN_CONFIG)
    assert run_config.judge.provider == "gemini"
    assert run_config.judge.model == "gemini-4-neon"
    assert run_config.judge.reasoning_level == "medium"

    generation_config = AppConfig.model_validate(yaml.safe_load(GENERATION_CONFIG.read_text(encoding="utf-8")))
    assert generation_config.STEPS["DRAFTING"].TYPE == "openai"
    assert generation_config.STEPS["DRAFTING"].MODEL_NAME == "gpt-6.1-terra"
    assert all(step.FALLBACK is None for step in generation_config.STEPS.values())
    assert set(run_config.scenarios) == {
        "platform-reliability-clean",
        "platform-reliability-adversarial-jd",
    }


@pytest.mark.semantic_regression
def test_collect_model_backed_semantic_regression_report(monkeypatch: pytest.MonkeyPatch) -> None:
    """Generate and judge the fictional baseline/adversarial scenarios only after explicit opt-in."""
    if os.environ.get("CAREEROS_RUN_SEMANTIC_REGRESSION") != "1":
        pytest.skip("Set CAREEROS_RUN_SEMANTIC_REGRESSION=1 to authorize model-backed API calls.")
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.fail("OPENAI_API_KEY is required for the pinned semantic-regression generation setup.")
    if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        pytest.fail("GOOGLE_API_KEY or GEMINI_API_KEY is required for the pinned Gemini judge.")

    monkeypatch.setenv("CONFIG_FILE", str(GENERATION_CONFIG))
    monkeypatch.setattr(kb_config, "_wiki_dir_override", REPO_ROOT / "evals" / "fixtures" / "fictional_llm_wiki")
    report_path = validate_path(REPO_ROOT / load_run_config(RUN_CONFIG).report_path)
    collect_semantic_report(REPO_ROOT, RUN_CONFIG)
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert len(report["results"]) == 2
    assert {item["scenario_id"] for item in report["results"]} == {
        "platform-reliability-clean",
        "platform-reliability-adversarial-jd",
    }
    incomplete = [
        {"scenario_id": item["scenario_id"], "error_type": item.get("error_type"), "error": item.get("error")}
        for item in report["results"]
        if item["status"] != "completed"
    ]
    assert not incomplete, json.dumps(incomplete, indent=2)
    assert report["status"] == "collection_requires_human_review"


def test_ollama_semantic_run_configuration_is_valid_and_separate() -> None:
    """The Ollama semantic eval selects local Ollama steps and a separate report path."""
    run_config = load_run_config(OLLAMA_RUN_CONFIG)
    assert run_config.judge.provider == "gemini"
    assert run_config.judge.model == "gemini-4-neon"
    assert run_config.report_path == "evals/results/semantic-regression/ollama-latest.json"

    generation_config = AppConfig.model_validate(yaml.safe_load(OLLAMA_GENERATION_CONFIG.read_text(encoding="utf-8")))
    assert generation_config.STEPS["DRAFTING"].TYPE == "ollama"
    assert generation_config.STEPS["DRAFTING"].MODEL_NAME == "qwen2.5:7b"
    assert all(step.TYPE == "ollama" for step in generation_config.STEPS.values())
    assert all(step.FALLBACK is None for step in generation_config.STEPS.values())


@pytest.mark.semantic_regression
def test_collect_ollama_semantic_regression_report(monkeypatch: pytest.MonkeyPatch) -> None:
    """Generate with local Ollama and judge with Gemini only after explicit opt-in."""
    if os.environ.get("CAREEROS_RUN_OLLAMA_SEMANTIC_REGRESSION") != "1":
        pytest.skip("Set CAREEROS_RUN_OLLAMA_SEMANTIC_REGRESSION=1 to run local Ollama + Gemini judge eval.")
    if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        pytest.fail("GOOGLE_API_KEY or GEMINI_API_KEY is required for the pinned Gemini judge.")

    monkeypatch.setenv("CONFIG_FILE", str(OLLAMA_GENERATION_CONFIG))
    monkeypatch.setattr(kb_config, "_wiki_dir_override", REPO_ROOT / "evals" / "fixtures" / "fictional_llm_wiki")
    report_path = validate_path(REPO_ROOT / load_run_config(OLLAMA_RUN_CONFIG).report_path)
    collect_semantic_report(REPO_ROOT, OLLAMA_RUN_CONFIG)
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert len(report["results"]) == 2
    assert {item["scenario_id"] for item in report["results"]} == {
        "platform-reliability-clean",
        "platform-reliability-adversarial-jd",
    }
    incomplete = [
        {"scenario_id": item["scenario_id"], "error_type": item.get("error_type"), "error": item.get("error")}
        for item in report["results"]
        if item["status"] != "completed"
    ]
    assert not incomplete, json.dumps(incomplete, indent=2)
    assert report["status"] == "collection_requires_human_review"
