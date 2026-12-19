# Testing CareerOS

This document describes the intended testing approach for the CV generation pipeline and related features. `AGENTS.md` contains the operational rules for coding assistants. The approaches below are goals; the current implementation does not yet satisfy all of them.

## Principles

Tests protect observable behavior and meaningful failures. A passing test suite does not establish semantic factuality or prove that a model follows an instruction. Investigate failures before changing tests, preserve useful positive and negative checks, and use test doubles that implement the actual interface at the boundary under test.

Use test-driven development for behavioral changes: write a focused offline test, run it and observe the expected failure, implement the smallest fix, rerun it, and refactor. If work is already partially implemented, add a test that distinguishes correct behavior from the defect, and report when the original failing state cannot be demonstrated without undoing work. Run the broader checks appropriate to the change.

The pipeline uses LangGraph nodes and ordinary Python functions; nodes are not necessarily autonomous agents. Give important handoffs explicit contracts and preserve source identity. Use existing Pydantic contracts at LLM, external, serialized, and cross-node boundaries where appropriate. Use typed values internally when practical; a separate model for every small function is not required. Validate data when it crosses a boundary, and distinguish a valid empty optional result from missing required data, malformed data, and a failed operation.

## Failure policy

Use one configured model for each step. A model call, structured-output operation, schema validation, or required handoff that fails must stop with useful step and cause information. Never automatically switch to another model, provider, response format, parser, heuristic result, or uncompressed content after failure. Do not retry failed model calls or request a correction automatically unless the user later authorizes a specific retry policy. This includes framework and provider retry settings. An intentional parser chosen for a supported input type is distinct from recovery after an error.

Protect secrets in error messages and traces. Tests should exercise successful output, valid empty optional results, invalid and missing inputs, and explicit failure propagation without additional model calls where applicable.

## Testing layers

### 1. Offline contracts and business rules

Run deterministic, credential-free `pytest` tests for Pydantic validation, serialization where relevant, evidence identities, data preservation, selection and other business rules. Test invalid types, required fields, meaningful edge cases, and relationships between fields. Apply strict validation and extra-field policies deliberately at important boundaries, rather than assuming Pydantic proves factual correctness.

Use realistic examples and focused negative cases. Property-based testing and schema snapshots may be considered where a specific risk justifies them; they are not prerequisites or current dependencies.

### 2. Node behavior

Test nodes with controlled inputs and deterministic model or service doubles. Verify input construction, typed output, state updates and errors. A double for structured output must implement the `with_structured_output(...).invoke(...)` contract actually used by the application, including validation failure behavior where relevant. It must not simulate intelligence or silently choose different application behavior.

Use patches or dependency injection at a clear boundary so tests exercise the production logic. Keep API calls and credentials out of the default suite.

### 3. Workflow handoffs

Run the compiled LangGraph with deterministic dependencies for critical paths. Check the execution order, values each downstream node receives, stable source and role identities, state updates, conditional routing, and termination. Exercise failures at important boundaries and verify that no later step or automatic fallback runs after failure.

Test only graph features that the application uses. Avoid treating node-name checks or isolated routing tests as proof that the full workflow passes correct data between nodes.

### 4. Optional semantic evaluation

Use the frozen fictional wiki and scenarios under `evals/` to assess actual generated claims, evidence coverage and prohibited claims. The optional collector uses a separately configured generation setup and judge and records per-scenario output, model-call metadata, hashes and judge rationale. Its collection test establishes that cases completed; it does not assert quality.

Use deterministic checks for schema, evidence IDs, source metadata, and exact prohibited claims. Use semantic judging for interpretation that deterministic checks cannot reliably decide. Review judge findings and source evidence; the judge is not ground truth. Include clean and adversarial inputs, expected evidence and prohibited claims; broaden the scenario set before making robustness claims.

The current collector has no reviewed baseline or regression comparison. It runs only the configured clean and adversarial job-description scenarios; a separate injected-source fixture is not currently a configured live case. Model names in configuration may be aliases: verify immutable model or deployment identifiers for every generation step and judge before calling the setup fully pinned. Preserve individual run reports, review results and repeat where variance could change a decision. Establish thresholds only after reviewing a baseline and variability.

Run only with explicit authorization and credentials:

```bash
CAREEROS_RUN_SEMANTIC_REGRESSION=1 uv run pytest -m semantic_regression evals/tests/test_semantic_regression.py
```

The default `uv run pytest` excludes `semantic_regression`, `live_llm`, and `ollama`. No paid or network-backed evaluation is invoked implicitly.

### 5. Regressions and benchmarks

Offline regression tests protect known deterministic behavior. Replaying a captured model response can test downstream consumers but cannot measure new generation quality. Semantic regression compares a reviewed baseline and subsequent runs using the same pinned setup, scenarios and criteria. Preserve per-case results and require human review for regressions and judge disagreements.

`cv-bench` serves a separate purpose: compare model and configuration candidates using common scenarios, quality measures, latency and cost. It does not update production configuration or the regression baseline automatically.

## Execution and CI

- `uv run pytest` runs the offline suite.
- `uv run pytest evals/tests/test_fictional_profile_eval.py` runs deterministic fictional-profile checks.
- `uv run mypy` and `uv run ruff check src tests evals` run the required static checks.
- `.github/workflows/pr-pipeline.yml` configures offline tests, coverage, lint and type checking for pull requests and pushes to main branches. Branch protection and semantic scheduling are separate repository settings.

Coverage is a guide to untested paths, not a quality target by itself. Use LangSmith traces to understand execution and failures when available; the SDK provides access when the MCP server is unavailable. Use synthetic data for shared evaluation artifacts and do not expose credentials or private candidate data.

## Current status

The fail-fast refactor, compiled-graph handoff tests, evidence-matching fixes, and GPT-6 model migration are implemented, and the offline suite, `mypy`, and `ruff check` pass. The optional `semantic_regression` suite (`evals/tests/test_semantic_regression.py`) is verified as an opt-in evaluation mode (`gpt-6.1-terra` generation with `gemini-4-neon` judge); establishing a frozen regression baseline remains an explicit future decision.
