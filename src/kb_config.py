"""Strongly-typed Pydantic v2 configuration loader and LLM factory for CareerOS."""

import os
from pathlib import Path
from typing import Any
import warnings

from dotenv import load_dotenv
import langchain_google_genai
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
import yaml

from schemas.config_models import AppConfig

# Suppress LangChain's pending deprecation warnings regarding cache allowed_objects
warnings.filterwarnings("ignore", message=".*allowed_objects.*")

load_dotenv()

CONFIG_PATH = Path("config.yaml")
DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"

_wiki_dir_override: Path | None = None
_gemini_model_cache: dict[tuple[str, float], Any] = {}


def _resolve_config_file() -> Path:
    """Resolve the active config.yaml file path or raise FileNotFoundError."""
    env_config = os.getenv("CONFIG_FILE")
    if env_config:
        config_p = Path(env_config)
        if config_p.exists():
            return config_p
        raise FileNotFoundError(f"Configuration file specified by CONFIG_FILE does not exist: {config_p}")
    if CONFIG_PATH.exists():
        return CONFIG_PATH
    if DEFAULT_CONFIG_PATH.exists():
        return DEFAULT_CONFIG_PATH
    raise FileNotFoundError(
        "Configuration file not found. Ensure 'config.yaml' exists in the workspace root "
        "or set the 'CONFIG_FILE' environment variable."
    )


def load_config() -> dict[str, Any]:
    """Load raw dictionary from config.yaml and validate it via the AppConfig Pydantic model."""
    config_path = _resolve_config_file()
    with open(config_path, "r", encoding="utf-8") as f:
        raw_data = yaml.safe_load(f) or {}
    if not isinstance(raw_data, dict):
        raise ValueError(f"Configuration file {config_path} must contain a YAML mapping.")
    AppConfig.model_validate(raw_data)
    return raw_data


def load_typed_config() -> AppConfig:
    """Load and return the strongly-typed AppConfig Pydantic v2 instance."""
    raw = load_config()
    if isinstance(raw, AppConfig):
        return raw
    return AppConfig.model_validate(raw)


def set_wiki_dir(path: Path | str | None) -> None:
    """Set a runtime override for the wiki directory (e.g. from CLI flags)."""
    global _wiki_dir_override
    if path:
        _wiki_dir_override = Path(str(path).strip())
    else:
        _wiki_dir_override = None


def get_wiki_dir() -> Path:
    """Return the Path to the llm-wiki directory from runtime override or Pydantic AppConfig."""
    if _wiki_dir_override is not None:
        return _wiki_dir_override
    return load_typed_config().PATHS.WIKI_DIR


def get_output_dir() -> Path:
    """Return the export directory for clean drafts and compiled documents from Pydantic AppConfig."""
    return load_typed_config().PATHS.OUTPUT_DIR


def get_strategy_default() -> str:
    """Return the default regional strategy from Pydantic AppConfig."""
    return load_typed_config().DEFAULTS.STRATEGY


def get_track_default() -> str:
    """Return the default career track from Pydantic AppConfig (empty string enables dynamic stream matching)."""
    return load_typed_config().DEFAULTS.TRACK


def get_ollama_num_ctx() -> int:
    """Return OLLAMA_NUM_CTX from Pydantic AppConfig (uses schema default only if omitted in config.yaml)."""
    return load_typed_config().OLLAMA_NUM_CTX


def get_ollama_base_url() -> str:
    """Return OLLAMA_BASE_URL from Pydantic AppConfig (uses schema default only if omitted in config.yaml)."""
    return load_typed_config().OLLAMA_BASE_URL


def _is_openai_reasoning_model(model_name: str) -> bool:
    """Return True for OpenAI reasoning model families where temperature is disallowed unless reasoning is 'none'."""
    lowered = model_name.strip().lower()
    return lowered.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6"))


def _build_openai_model(
    model_name: str,
    temperature: float,
    format: str | None,
    reasoning_effort: str | None = None,
) -> Any:
    kwargs: dict[str, Any] = {"max_retries": 0}
    if format == "json":
        kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    if _is_openai_reasoning_model(model_name) and reasoning_effort != "none":
        return ChatOpenAI(model=model_name, **kwargs)
    return ChatOpenAI(model=model_name, temperature=temperature, **kwargs)


def _build_ollama_model(
    model_name: str, base_url: str, temperature: float, format: str | None, num_ctx: int
) -> Any:
    kwargs: dict[str, Any] = {}
    if format:
        kwargs["format"] = format
    return ChatOllama(
        model=model_name,
        base_url=base_url,
        temperature=temperature,
        num_ctx=num_ctx,
        **kwargs,
    )


def _build_gemini_model(model_name: str, temperature: float) -> Any:
    cls = langchain_google_genai.ChatGoogleGenerativeAI
    cache_key = (model_name, float(temperature))
    # Only use cache when cls is the real class (not patched by a unit test mock)
    if isinstance(cls, type) and cache_key in _gemini_model_cache:
        return _gemini_model_cache[cache_key]

    instance = cls(model=model_name, temperature=temperature, max_retries=0)
    if isinstance(cls, type):
        _gemini_model_cache[cache_key] = instance
    return instance


def get_model_for_step(step_name: str, temperature: float = 0, format: str | None = None) -> Any:
    """Return an LLM instance for a pipeline step resolved strictly from Pydantic AppConfig."""
    cfg = load_typed_config()
    if step_name not in cfg.STEPS:
        raise KeyError(
            f"Pipeline step '{step_name}' is not defined in config.yaml under 'STEPS'. "
            f"Please define it in your configuration."
        )

    step_config = cfg.STEPS[step_name]
    model_type = step_config.TYPE
    if not model_type:
        raise ValueError(
            f"Pipeline step '{step_name}' in config.yaml is missing required 'TYPE' "
            f"(e.g. 'gemini', 'openai', 'ollama')."
        )

    model_name = step_config.MODEL_NAME or cfg.MODELS.get(model_type)
    if not model_name:
        raise ValueError(
            f"No {model_type} model configured for step '{step_name}'. "
            f"Specify 'MODEL_NAME' under STEPS.{step_name} or MODELS.{model_type} in config.yaml."
        )

    if model_type == "openai":
        return _build_openai_model(
            model_name,
            temperature,
            format,
            reasoning_effort=step_config.REASONING_EFFORT,
        )
    if model_type == "ollama":
        return _build_ollama_model(model_name, cfg.OLLAMA_BASE_URL, temperature, format, num_ctx=cfg.OLLAMA_NUM_CTX)
    if model_type == "gemini":
        return _build_gemini_model(model_name, temperature)

    raise ValueError(f"Invalid TYPE for step '{step_name}': {model_type}")


def get_step_config_summary(step_name: str) -> dict[str, Any]:
    """Return configured provider, model name, and reasoning settings for a pipeline step."""
    cfg = load_typed_config()
    if step_name not in cfg.STEPS:
        raise KeyError(f"Pipeline step '{step_name}' is not defined in config.yaml under 'STEPS'.")
    step_config = cfg.STEPS[step_name]
    model_type = step_config.TYPE
    model_name = step_config.MODEL_NAME or (cfg.MODELS.get(model_type) if model_type else None)
    return {
        "step": step_name,
        "provider": model_type,
        "model_name": model_name,
        "reasoning_effort": step_config.REASONING_EFFORT,
        "config_file": str(_resolve_config_file()),
    }


def get_model(temperature: float = 0) -> Any:
    """Legacy wrapper for global model instantiation."""
    return get_model_for_step("REFINEMENT", temperature=temperature)


def get_scoring_config() -> dict[str, Any]:
    """Return the validated scoring configuration dictionary from Pydantic AppConfig."""
    return load_typed_config().SCORING.model_dump()


def get_coverage_selection_enabled() -> bool:
    """Return whether coverage-aware evidence selection is enabled in Pydantic AppConfig."""
    return load_typed_config().GENERATION.ENABLE_COVERAGE_SELECTION


def get_coverage_selection_config() -> dict[str, Any]:
    """Return the validated coverage-aware evidence selection configuration from Pydantic AppConfig."""
    return load_typed_config().GENERATION.COVERAGE_SELECTION.model_dump()
