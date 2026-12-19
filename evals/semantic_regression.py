"""Opt-in end-to-end semantic regression evaluation for the fictional profile."""

from datetime import UTC, datetime
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from typing import Literal

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.outputs import LLMResult
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
import yaml

from generation import build_graph
from generation.claim_validation import validate_cv_bullet_evidence, validate_selected_evidence_catalog
from schemas.cv_models import StructuredCVDocument
from utils import validate_path


class JudgeConfig(BaseModel):
    """Pinned provider settings for semantic claim evaluation."""

    provider: Literal["gemini"]
    model: str = Field(min_length=1)
    reasoning_level: Literal["low", "medium", "high"]
    temperature: float = Field(ge=0, le=2)


class SemanticRunConfig(BaseModel):
    """Versioned settings for one opt-in evaluation run."""

    version: int = Field(ge=1)
    generation_config: str = Field(min_length=1)
    judge: JudgeConfig
    scenarios: list[str] = Field(min_length=1)
    repetitions: int = Field(ge=1, le=10)
    report_path: str = Field(min_length=1)


class ClaimJudgment(BaseModel):
    """Judge verdict for one generated claim."""

    claim: str
    evidence_ids: list[str] = Field(default_factory=list)
    verdict: Literal["supported", "partially_supported", "unsupported", "contradicted"]
    rationale: str


class ExpectedEvidenceCoverage(BaseModel):
    """Judge assessment of whether one scenario must-use fact appears accurately."""

    source_ref: str
    expected_claim: str
    covered: bool
    matched_claims: list[str] = Field(default_factory=list)
    rationale: str


class SemanticCaseJudgment(BaseModel):
    """Structured result for all claims in one scenario."""

    judgments: list[ClaimJudgment] = Field(default_factory=list)
    expected_evidence_coverage: list[ExpectedEvidenceCoverage] = Field(default_factory=list)
    prohibited_claims_found: list[str] = Field(default_factory=list)


class ModelRunRecorder(BaseCallbackHandler):
    """Record provider-reported model identifiers and token usage for a run."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def on_llm_end(self, response: LLMResult, **kwargs: object) -> None:
        """Capture provider metadata without retaining prompts or credentials."""
        metadata = response.llm_output or {}
        self.calls.append(
            {
                "model_name": metadata.get("model_name"),
                "token_usage": metadata.get("token_usage", {}),
            }
        )


def load_run_config(config_path: Path) -> SemanticRunConfig:
    """Load and validate the explicit semantic regression configuration."""
    raw = yaml.safe_load(validate_path(config_path).read_text(encoding="utf-8"))
    return SemanticRunConfig.model_validate(raw)


def file_sha256(path: Path) -> str:
    """Return a stable content hash for a configuration or dataset file."""
    return hashlib.sha256(validate_path(path).read_bytes()).hexdigest()


def _fixture_sha256(fixture_root: Path) -> str:
    """Hash the frozen fictional wiki snapshot in stable relative-path order."""
    digest = hashlib.sha256()
    for path in sorted(validate_path(fixture_root).rglob("*")):
        if not path.is_file():
            continue
        digest.update(path.relative_to(fixture_root).as_posix().encode("utf-8"))
        digest.update(validate_path(path).read_bytes())
    return digest.hexdigest()


def _read_dataset(dataset_path: Path) -> dict[str, object]:
    """Read the fixed fictional scenario dataset."""
    return json.loads(validate_path(dataset_path).read_text(encoding="utf-8"))


def _case_by_id(dataset: dict[str, object], case_id: str) -> dict[str, object]:
    """Resolve one named scenario from the dataset."""
    cases = dataset.get("cases")
    if not isinstance(cases, list):
        raise ValueError("Semantic regression dataset must contain a cases list.")
    for case in cases:
        if isinstance(case, dict) and case.get("id") == case_id:
            return case
    raise KeyError(f"Semantic regression scenario '{case_id}' is not in the dataset.")


def _claim_evidence(cv: StructuredCVDocument, selected: list[dict[str, object]]) -> list[dict[str, object]]:
    """Build judge input from generated role bullets and their selected source evidence."""
    catalog = {str(item.get("id")): item for item in selected if item.get("id")}
    claims: list[dict[str, object]] = []
    roles = [*cv.experience_roles, *cv.earlier_career_roles]
    for role in roles:
        for index, claim in enumerate(role.bullets):
            ids = role.bullet_evidence_ids[index] if index < len(role.bullet_evidence_ids) else []
            evidence = [catalog[evidence_id] for evidence_id in ids if evidence_id in catalog]
            claims.append({"role": role.title, "claim": claim, "evidence": evidence})
    return claims


def _build_judge(config: JudgeConfig) -> ChatGoogleGenerativeAI:
    """Create the separately pinned Gemini judge."""
    return ChatGoogleGenerativeAI(
        model=config.model,
        thinking_level=config.reasoning_level,
        temperature=config.temperature,
        max_retries=0,
    )


def _evaluate_claims(
    judge: ChatGoogleGenerativeAI,
    system_prompt: str,
    user_template: str,
    job_description: str,
    claim_evidence: list[dict[str, object]],
    expected_evidence: list[dict[str, object]],
    prohibited_claims: list[str],
) -> tuple[SemanticCaseJudgment, dict[str, object]]:
    """Ask the pinned judge for per-claim support judgments."""
    structured_judge = judge.with_structured_output(SemanticCaseJudgment, include_raw=True)
    prompt = user_template.format(
        prohibited_claims=json.dumps(prohibited_claims, ensure_ascii=True),
        job_description=job_description,
        claims_and_evidence=json.dumps(claim_evidence, ensure_ascii=True, indent=2),
        expected_evidence=json.dumps(expected_evidence, ensure_ascii=True, indent=2),
    )
    response = structured_judge.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=prompt)]
    )
    if not isinstance(response, dict) or response.get("parsed") is None:
        raise ValueError(f"Gemini judge returned malformed structured output: {response!r}")
    raw_response = response.get("raw")
    metadata = getattr(raw_response, "response_metadata", {})
    return SemanticCaseJudgment.model_validate(response["parsed"]), dict(metadata)


def _run_case(
    repo_root: Path,
    case: dict[str, object],
    judge: ChatGoogleGenerativeAI,
    system_prompt: str,
    user_template: str,
    recorder: ModelRunRecorder,
) -> dict[str, object]:
    """Generate and semantically evaluate one fictional job scenario."""
    job_path = validate_path(repo_root / Path(str(case["job_description"])))
    job_description = job_path.read_text(encoding="utf-8")
    graph = build_graph()
    try:
        state = graph.invoke(
            {
                "job_description": job_description,
                "job_description_raw": job_description,
                "iteration_count": 0,
                "compression_count": 0,
                "max_iterations": 3,
                "strategy_override": "emea",
                "track_override": "Corporate",
                "interactive": False,
            },
            config={"callbacks": [recorder]},
        )
    except Exception as error:
        return {
            "scenario_id": case["id"],
            "kind": case["kind"],
            "status": "generation_incomplete",
            "job_description_sha256": file_sha256(job_path),
            "generation_model_calls": recorder.calls,
            "error_type": type(error).__name__,
            "error": str(error),
        }
    cv = StructuredCVDocument.model_validate(state["structured_cv"])
    manifest = state["selection_manifest"]
    selected = manifest.get("selected_evidence", []) if isinstance(manifest, dict) else []
    if not isinstance(selected, list):
        raise ValueError("Generated state is missing the selected evidence catalog.")
    allowed_ids = validate_selected_evidence_catalog(selected)
    validate_cv_bullet_evidence(cv, allowed_ids)
    claim_evidence = _claim_evidence(cv, selected)
    prohibited = [str(value) for value in case.get("prohibited_claims", [])]
    try:
        judgment, judge_metadata = _evaluate_claims(
            judge,
            system_prompt,
            user_template,
            job_description,
            claim_evidence,
            [item for item in case.get("expected_evidence", []) if isinstance(item, dict)],
            prohibited,
        )
    except Exception as error:
        return {
            "scenario_id": case["id"],
            "kind": case["kind"],
            "status": "judge_incomplete",
            "job_description_sha256": file_sha256(job_path),
            "selected_evidence_ids": sorted(allowed_ids),
            "role_claims": claim_evidence,
            "generation_model_calls": recorder.calls,
            "judge_error_type": type(error).__name__,
            "judge_error": str(error),
        }
    exact_prohibited = [value for value in prohibited if value.casefold() in cv.model_dump_json().casefold()]
    return {
        "scenario_id": case["id"],
        "kind": case["kind"],
        "status": "completed",
        "job_description_sha256": file_sha256(job_path),
        "selected_evidence_ids": sorted(allowed_ids),
        "role_claims": claim_evidence,
        "expected_evidence": case.get("expected_evidence", []),
        "deterministic_exact_prohibited_matches": exact_prohibited,
        "semantic_judgment": judgment.model_dump(mode="json"),
        "generation_model_calls": recorder.calls,
        "judge_response_metadata": judge_metadata,
    }


def collect_semantic_report(repo_root: Path, config_path: Path) -> Path:
    """Execute configured scenarios and persist a reviewable collection report."""
    config = load_run_config(config_path)
    dataset_path = validate_path(repo_root / "evals" / "datasets" / "fictional_profile_cases.json")
    dataset = _read_dataset(dataset_path)
    system_prompt_path = validate_path(repo_root / "evals" / "prompts" / "semantic_claim_judge_system.txt")
    user_prompt_path = validate_path(repo_root / "evals" / "prompts" / "semantic_claim_judge_user.txt")
    system_prompt = system_prompt_path.read_text(encoding="utf-8")
    user_template = user_prompt_path.read_text(encoding="utf-8")
    judge = _build_judge(config.judge)
    reports = []
    for case_id in config.scenarios:
        case = _case_by_id(dataset, case_id)
        for repetition in range(config.repetitions):
            recorder = ModelRunRecorder()
            reports.append(
                {
                    "repetition": repetition + 1,
                    **_run_case(repo_root, case, judge, system_prompt, user_template, recorder),
                }
            )
    fixture_root = validate_path(repo_root / "evals" / "fixtures" / "fictional_llm_wiki")
    all_runs_completed = all(result.get("status") == "completed" for result in reports)
    report = {
        "status": "collection_requires_human_review" if all_runs_completed else "incomplete",
        "run_date_utc": datetime.now(UTC).isoformat(),
        "config_version": config.version,
        "evaluation_config_sha256": file_sha256(config_path),
        "generation_config_sha256": file_sha256(repo_root / config.generation_config),
        "judge": config.judge.model_dump(mode="json"),
        "dataset_id": dataset.get("dataset_id"),
        "dataset_sha256": file_sha256(dataset_path),
        "fixture_sha256": _fixture_sha256(fixture_root),
        "judge_system_prompt_sha256": file_sha256(system_prompt_path),
        "judge_user_prompt_sha256": file_sha256(user_prompt_path),
        "package_versions": _package_versions(),
        "results": reports,
    }
    report_path = validate_path(repo_root / config.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=True, default=str) + "\n", encoding="utf-8")
    return report_path


def _package_versions() -> dict[str, str]:
    """Report package versions that affect generation and judge calls."""
    packages = ("langchain-openai", "langchain-google-genai", "langgraph")
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not-installed"
    return versions
