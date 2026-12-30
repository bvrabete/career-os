# AGENTS.md — Career Operating System (CareerOS)

This is the canonical repository instruction for coding assistants working in CareerOS. Keep operational rules here; use `README.md` for current user-facing product behavior and architecture. The instructions describe intended invariants, not proof that every invariant is already enforced by the code.

---

## 1. Project Overview & Core Mission

**CareerOS** is an AI-powered operating system for career knowledge management and tailored document generation. It integrates:
1. **A Semantic Knowledge Graph (LLM-Wiki)**: A canonical, versioned, file-based database storing the candidate's career history, skills, education, projects, patents, notes, and past applications.
2. **Wiki Ingestion Pipeline (`kb-ingest`)**: An automated extraction and normalization engine that parses raw resumes, cover letters, and performance notes into structured YAML/Markdown files conforming strictly to schema.
3. **Tailored Generation Pipeline (`cv-gen`)**: A LangGraph-based pipeline that selects source-backed career evidence, drafts and refines a CV for a job description, checks selected evidence references, and produces an advisory HR/ATS review.
4. **Standalone Document Compiler (`doc-gen`)**: Direct renderer from Markdown to production-ready styled PDF (WeasyPrint) and Word (.docx).

---

## 2. Core Mandates & Hierarchy of Truth

### The Canonical Wiki Principle
- **The Wiki is Master**: The `<LLM_WIKI_DIR>/wiki/` directory is the single source of truth.
- **Factuality goal**: Never invent, extrapolate, or embellish roles, dates, or achievements. The current deterministic evidence gate covers experience and earlier-career achievement bullets; it does not yet verify every factual field in a CV. Do not describe the system as guaranteeing zero hallucinations.

### The Total Recall Master Archive Principle
- **Exhaustive-history goal**: Preserve all supplied career history, milestones, accomplishments, metrics, and technical contributions in the wiki. This is a recall objective, not a claim that ingestion has already achieved 100% extraction.
- **Zero Pre-Filtering or Length Budgets in the Wiki**: Ingestion and maintenance pipelines must NEVER drop, summarize away, or truncate achievements to "save space". A single role may contain 30, 40, or more achievements.
- **Separation of Concerns**:
  - The **Wiki** maximizes recall, evidence retention, and historical completeness.
  - The **CV Generation Pipeline (`cv-gen`)** selects relevant evidence for the target document and page budget configured by the user or applicable strategy. Do not hardcode a universal evidence percentage, document type, or page limit.

### Semantic Integrity Tiers
- **Tier 1: Factual Records (`wiki/experiences/`, `wiki/education/`, `wiki/projects/`, `wiki/patents/`)**
  - Canonical employment and credential history. If an experience or credential does not exist here, the candidate never held it.
- **Tier 2: Reflective & Qualitative Artifacts (`wiki/cover-letters/`, `wiki/notes/`, `wiki/synthesis/`)**
  - Performance reviews, personal reflections ("My Voice"), and historical applied CVs. Used strictly for tone, narrative voice, and alignment—never as factual employment history.
- **Tier 3: Raw Archive (`raw/` or incoming documents)**
  - Unstructured input files used solely for parsing, extraction, and verification.

### Schema & Source Traceability
- Wiki entries should conform to `<LLM_WIKI_DIR>/schema.md`; use the project's validators where available and report unvalidated assumptions accurately.
- All extracted entities must record their raw file origin in the `sources` YAML frontmatter field.

---

## 3. System Architecture & Workflows

### Ingestion Architecture (`kb-ingest`)

```
Raw Sources (PDF, DOCX, MD)
       │
       ▼
 Parser (pypdf for digital PDFs, docling for scanned/OCR)
       │
       ▼
 Classifier (Identifies document type: experience, cover_letter, supplemental)
       │
       ▼
 Polymorphic Extractor (Structured entity extraction)
       │
       ▼
 Resolver (Entity & organization alias mapping via mappings.md)
       │
       ▼
 Generator (Schema-compliant Markdown/YAML drafting)
       │
       ▼
 Merger (Enrich existing file or create date-bound entry)
       │
       ▼
 Validator (Self-healing YAML parser & schema check)
       │
       ▼
 Writer (Persist to <LLM_WIKI_DIR>/wiki/)
```

### Generation Architecture (`cv-gen`)

```
Job Description (JD) + LLM-Wiki
       │
       ▼
 [ANALYSIS Node]
   Extracts target persona, role, organization, key skills, and regional strategy.
       │
       ▼
 [RETRIEVAL Node]
   - Loads and ranks experience, education, skills, projects, patents, notes, and strategy context.
   - Resolves timeline overlaps and builds role evidence bundles.
       │
       ▼
 [REQUIREMENT MAPPING + EVIDENCE SELECTION]
   - Normalizes job requirements and candidate evidence, then ranks evidence for coverage and budget.
   - Uses structured evidence IDs and an auditable selection/compression manifest.
       │
       ▼
 [DRAFTING + REFINEMENT]
   - Produces and refines a typed structured CV under the selected strategy and budget.
       │
       ▼
 [EVIDENCE VALIDATION + HR/ATS REVIEW]
   - Blocks export when checked role-bullet evidence references are invalid.
   - Produces an advisory HR/ATS critique; this review does not establish factual support.
       │
       ▼
 [RENDER + EXPORT]
   - Renders the validated structured CV and saves the application dossier and run context under the configured applications directory.
   - Optionally compiles PDF and DOCX outputs.
```

---

## 4. Setup, Environment & CLI Commands

Package and runtime management uses **`uv`** with Python 3.12+.

### Installation

```bash
# Core installation (cv-gen, doc-gen, ats-audit, kb-cleanup)
uv sync

# Extended installation including ingestion dependencies (docling, pypdf)
uv sync --group ingest

# Development and testing tools
uv sync --group dev
```

### Environment Variables
Configure `.env` based on `.env.example` for secrets only:
- `OPENAI_API_KEY`: Required for high-fidelity drafting and synthesis.
- `GEMINI_API_KEY`: Required when using Gemini model configurations.
- Ollama endpoint (default `http://localhost:11434`) when using local models.

Configure operational paths, including the wiki directory, in `config.yaml` under `PATHS` or through supported CLI options. Do not put filesystem paths in `.env`.

### Key Commands

```bash
# Bootstrap a new external knowledge base
uv run kb-init --wiki-dir /path/to/llm-wiki

# Ingest career sources into the wiki
uv run kb-ingest --dir /path/to/raw/sources/ --wiki-dir /path/to/llm-wiki
uv run kb-ingest --dir /path/to/cover-letters/ --wiki-dir /path/to/llm-wiki

# Generate tailored CV (zero-config archives the application dossier under the wiki applications directory)
uv run cv-gen --jd job-descriptions/target_jd.txt --wiki-dir /path/to/llm-wiki

# Generate tailored CV with custom output, theming, and document compilation
uv run cv-gen --jd job-descriptions/target_jd.txt --out ai-generated-cvs/Tailored_CV.md --wiki-dir /path/to/llm-wiki --generate-pdf --generate-docx --template executive

# Standalone document rendering with theme selection
uv run doc-gen --input ai-generated-cvs/Tailored_CV.md --format pdf --template compact
uv run doc-gen --input ai-generated-cvs/Tailored_CV.md --format docx --template executive

# Audit wiki data or external profiles
uv run ats-audit --wiki-dir /path/to/llm-wiki
uv run kb-cleanup --wiki-dir /path/to/llm-wiki
```

---

## 5. Directory Structure

```
career-os/
├── .agents/                      # Agent instruction rules and tooling hooks
│   └── AGENTS.md                 # Agent guidelines
├── conductor/                    # Plans, architectural audits & intermediary discussion files (.gitignored, agent-accessible)
├── docs/                         # Technical guides and ATS scoring documentation
├── job-descriptions/             # Sample and active target job descriptions
├── ai-generated-cvs/             # Exported CV drafts and tailored outputs
├── llm-wiki.template/            # Seed templates, schemas, and default styles for bootstrapping
├── src/                          # Main application source code
│   ├── generation/               # CV generation graph, retrieval, selection, validation, and rendering
│   │   ├── graph.py              # LangGraph compilation & workflow definition
│   │   ├── nodes.py              # Analysis, retrieval, drafting, refinement, and review nodes
│   │   ├── selection_nodes.py    # Requirement mapping and evidence selection nodes
│   │   ├── evidence_mapping.py   # Candidate evidence normalization and requirement support
│   │   ├── evidence_selection.py # Coverage and content-budget selection
│   │   ├── evidence_nodes.py     # Evidence validation node
│   │   ├── claim_validation.py   # Deterministic evidence-reference checks
│   │   ├── state.py              # Pipeline state and typed evidence models
│   │   └── cv_renderer.py        # Deterministic structured-CV renderer
│   ├── ingestion/                # Wiki Ingestion pipeline
│   │   ├── graph.py              # Ingestion graph orchestration
│   │   ├── nodes.py              # Classifier, extractor, generator, merger nodes
│   │   ├── extraction.py         # Parsing and structured data extraction
│   │   ├── generation.py         # Schema-conforming generation logic
│   │   ├── helpers.py            # Normalization, alias resolution, YAML validation
│   │   └── state.py              # Ingestion state definitions
│   ├── prompts/                  # Externalized system prompts and Jinja templates
│   │   ├── cv_gen/               # Prompts for analyzer, drafter, auditor, compressors
│   │   └── ingestion/            # Prompts for classifier, extractors, mergers
│   ├── tools/                    # External auditing and diagnostic scripts
│   ├── cv_generator_graph.py     # Graph entrypoint compatibility wrapper
│   ├── docx_generator.py         # python-docx document builder
│   ├── pdf_generator.py          # WeasyPrint PDF compiler
│   ├── generate_cv.py            # CLI entrypoint: cv-gen
│   ├── generate_document_cli.py  # CLI entrypoint: doc-gen
│   ├── kb_cleanup.py             # CLI entrypoint: kb-cleanup
│   ├── kb_config.py              # Model and pipeline configuration loaders
│   ├── kb_ingest.py              # CLI entrypoint: kb-ingest
│   ├── kb_ingest_graph.py        # Ingestion graph entrypoint
│   ├── kb_skills_sync.py         # Skill synchronization utility
│   └── utils.py                  # Core utility functions, path security sanitizers
├── tests/                        # Offline unit/contract checks and opt-in integrations
├── evals/                        # Frozen synthetic data and offline/model-backed evaluation suites
├── pyproject.toml                # Project metadata, dependencies, and CLI script mappings
└── README.md                     # Human-facing documentation and project overview
```

---

## 6. Code Standards & Architecture Guidelines

All contributions in `src/`, `tests/`, and `evals/` must observe these engineering rules:

### Code Style & Formatting
- **PEP 8 Compliance**: Strictly enforced. Maximum line length is **120 characters**.
- **Imports**: All imports must reside exclusively at the top of the file. Inline or inside-function imports are strictly prohibited.
  - Import order: Standard library → Third-party libraries → Local project modules.
- **Ruff & Formatter**: Code must pass `ruff check` and formatting before submission.
- **DRY**: Keep one authoritative implementation for shared behavior. Extract shared logic when doing so clarifies ownership; avoid speculative abstractions and do not duplicate policy across code, prompts, and configuration.

### Typed Contracts and Validation
- Use Pydantic models for configuration, structured LLM inputs/outputs, and cross-node or external data contracts where the project already uses typed schemas. Validate at system boundaries and pass typed values internally where practical.
- Do not replace an existing Pydantic contract with ad hoc dictionaries or permissive parsing. Add or update model validators when fields, enums, aliases, or constraints change.
- Keep schema validation distinct from semantic factuality validation: a valid Pydantic response can still contain unsupported claims.

### Separation of Duties & Pipeline Node Boundaries
- **One Logical Stage per Graph Node**: Each LangGraph node owns one distinct logical responsibility with its own dedicated typed Pydantic output in pipeline state. Do not bundle distinct stages that have separate prompts, separate failure modes, or independently inspectable handoffs (e.g., JD interpretation, requirement extraction, and strategy selection) into a single node.
- **Per-Item Fan-Out Within One Stage Is Allowed**: A single-purpose node may invoke its configured step model across multiple items for that same responsibility (e.g., mapping multiple roles against requirements inside `requirement_mapper`) when the node's external contract remains one coherent stage.
- **Strict Stage Ownership (No Silent Upstream Re-Execution)**: Downstream nodes consume upstream typed state and fail fast (`ValueError`) if a required upstream artifact is missing; never silently re-run an upstream stage inside a downstream node as a fallback.
- **No Plausible Defaults for Missing Information**: Missing required information must never silently become a plausible fact. Structured LLM output models must use `extra="forbid"` and require every non-optional field without plausible defaults; genuinely absent source context must be represented explicitly with `null` / `"unknown"` / `"unspecified"` rather than fabricated defaults.
- **No Silent Strategy Fallbacks**: Never hardcode strategy or track slugs in `src/` or silently guess when multiple strategies fit or none match. Either resolve unambiguously from explicit wiki strategy rules or expose candidates/options for explicit user selection (and halt full export before downstream generation until resolved).

### Skills and Framework Guidance
Read the relevant repository skill before changing code that depends on its subject. Skill files are under `.agents/skills/`.

| Work area | Read first |
| --- | --- |
| Python environment, dependency and ecosystem choices | `ecosystem-primer/SKILL.md`; follow the Python standards in this document and the Python reference in `langgraph-fundamentals/references/python.md` when relevant |
| LangChain APIs, runnables, prompts, and structured output | `langchain-fundamentals/SKILL.md` |
| LangChain package selection or dependency changes | `langchain-dependencies/SKILL.md` |
| LangChain middleware | `langchain-middleware/SKILL.md` |
| Retrieval-augmented generation | `langchain-rag/SKILL.md` |
| LangGraph graph/state design | `langgraph-fundamentals/SKILL.md` and its Python reference |
| LangGraph persistence/checkpointing | `langgraph-persistence/SKILL.md` |
| LangGraph routing and decision models | `langgraph-decision-models/SKILL.md` |
| LangGraph human approval/interruption flows | `langgraph-human-in-the-loop/SKILL.md` |
| LangGraph CLI and local server workflows | `langgraph-cli/SKILL.md` |

There is no standalone Python-only skill in the current repository skill set; do not invent a path for one. Check whether a referenced skill exists before relying on it. The `eval-engineering` skill is for constructing and auditing agent tasks with the Harbor harness; it is not the default workflow for CareerOS unit tests, semantic regression evaluations, or `cv-bench` model comparisons.

### Type Annotations & Static Checking
- **Strict Typing**: All function parameters, return values, and module-level variables must include complete type annotations.
- Generic type syntax is required (e.g. `list[str]`, `dict[str, Any]`, `str | None`).
- No untyped calls or unbound variables permitted (Pyright / Pylance strict mode).

### File Size & Modular Decomposition
- **500-Line Maximum**: No single Python source file may exceed 500 lines.
- Complex sub-systems must be decomposed into dedicated subpackages containing:
  - `state.py`: TypedDict / Pydantic schemas.
  - `nodes.py`: Atomic graph node implementations.
  - `helpers.py`: Pure helper and utility routines.
  - `graph.py`: Graph wiring and state-machine compilation.

### Externalized Prompts & Zero-Hardcoding Mandate
- Long prompt templates, system instructions, and few-shot examples must be externalized into plain text (`.txt`), Markdown (`.md`), or YAML files inside `src/prompts/`. Never hardcode multi-paragraph prompts in Python source.
- **No Concrete Example Values in Output Schemas**: Never place concrete numeric scores (`"score": 45`, `"total_score": 90`), concrete pass booleans (`"pass": true`), fake person/company names (`"Jane Doe"`, `"Acme Corp"`), or hardcoded countries (`"Netherlands"`) inside JSON/YAML output blocks in prompts — smaller LLMs echo them verbatim. Always use neutral typed descriptors (`<integer 0-50>`, `<string: ...>`, `<enum1 | enum2>`).
- **Profession- & Geography-Agnostic by Default**: Generic prompts, schemas (`VALID_SKILL_CATEGORIES`), and `src/` modules must support any industry, profession, or country. Regional and career-track rules live exclusively in `<wiki_dir>/wiki/strategies/` YAML frontmatter and `config.yaml`.
- **Canonical Enum & Template Parity**: Every prompt (`analyzer.txt`, `drafter_system.txt`, `auditor.txt`) and `llm-wiki.template/wiki/strategies/` file must stay 100% 7-bit ASCII and match canonical Pydantic enums (`JobAnalysis.inferred.career_stream`, `VALID_EMPLOYMENT_TYPES`) and frontmatter keys (`type: strategy-location`, `regions`, `aliases`, `is_fallback`; `type: strategy-track`, `career_stream`, `career_levels`).
- **Mandatory CI Hygiene Gate**: Every prompt or strategy template change must pass `tests/test_prompt_and_template_hygiene.py`.

### Error Handling & LLM Interfacing
- Wrap external LLM calls and network operations in explicit try/except blocks with descriptive custom exceptions.
- Always coerce LLM response content to `str` before downstream consumption (e.g. `str(response.content)`).
- **One model per step; fail on error**: Use only the model configured for the step. Do not automatically switch models, providers, structured-output methods, or parsers after a model or validation failure. Do not automatically retry a failed model call or request a corrective response unless the user subsequently authorizes a specific policy. Audit framework and provider retry settings as well as application code. Surface the step and original cause without exposing secrets.

### Configuration & Fail-Fast Mandate
- **No Failure Substitution**: Never substitute heuristic guesses, mock data, uncompressed text, or dummy defaults after an error, pipeline failure, or schema-validation exception. Surface the failure with descriptive context. A valid empty optional result is distinct from a missing required value, malformed data, and an exception; define and validate these cases at each boundary. An intentionally selected parser or strategy for a supported input is not a recovery from a failure.
- **Strictly Config-Driven**: All model selections, step bindings, and operational paths must be resolved from `config.yaml` or explicit CLI flags. Never embed hardcoded fallback model names (e.g. `qwen2.5:7b`, `gpt-4o`, `gemma`) in Python source code.
- **Fail-Fast Principles**:
  - **No Silent Fallbacks**: Pipeline steps must raise exceptions on failures (missing step definitions, invalid LLM outputs, schema mismatches) rather than falling back to unvalidated heuristics.
  - **Missing Configuration File**: If `config.yaml` does not exist, immediately raise `FileNotFoundError` with clear setup instructions. Never return a phantom internal dummy configuration.
  - **Missing Step Binding**: If a pipeline step is invoked but absent in `config.yaml` under `STEPS`, immediately raise `KeyError`. Never silently fall back to an arbitrary default provider (e.g. Ollama).
  - **Missing Model Name**: If a step or provider does not specify `MODEL_NAME`, immediately raise `ValueError`.
  - **Secret Isolation**: Never place filesystem paths in `.env`. The `.env` file is strictly reserved for API credentials and secrets. Operational directories belong in `config.yaml` under `PATHS` or supported CLI options.

### Security & Path Validation (pythonsecurity:S8707)
- **Path Traversal Prevention**: To eliminate directory traversal vulnerabilities, all filesystem reads and writes must pass through `validate_path()` in [src/utils.py](src/utils.py). Never read or write paths provided by CLI parameters or LLM outputs without canonicalization and sanitization.

### Cognitive Complexity (SonarQube python:S3776)
Keep cognitive complexity **strictly below 15** per function/method:
- **Maximum 2 Levels of Nesting**: Extract deeply nested loops or conditionals into helper functions.
- **Return-Early / Guard Clauses**: Handle preconditions, empty collections, and errors at the top of functions.
- **Focused Functions (<= 30 lines)**: Functions should perform one single logical step. Orchestrators call atomic helpers.
- **Linear Logic**: Avoid complex chained boolean operations (`and`, `or`, `not`) and complex regex backtracking.

### Logging vs. Console UI
- **Internal Modules (`src/generation/`, `src/ingestion/`, `src/utils.py`)**:
  - Always use standard Python logging:
    ```python
    import logging
    logger = logging.getLogger(__name__)
    ```
  - Never call `print()` or `logging.basicConfig()` inside library modules.
- **CLI Scripts (`generate_cv.py`, `kb_ingest.py`, etc.)**:
  - May configure root logging in `main()`.
  - May use descriptive, emoji-enhanced `print()` calls (🚀, ✅, ❌, 📦, 🧹, ✨) for human-facing CLI progress.

### Git & Version Control Policy
- **User Manages Git Exclusively**: The user manages git directly. Agents must **NEVER** run git staging or commit commands (`git add`, `git commit`, `git push`, etc.).
- **No Check-Ins Without Prior User Review**: All code changes must remain unstaged in the working directory so the user can thoroughly inspect and review them before check-in.

### Planning & Intermediary Discussion Artifacts (`conductor/`)
- **Save Plans & Discussions in `conductor/`**: All implementation plans, architectural reviews, track specifications, and intermediary discussion files must be saved inside the workspace `conductor/` directory.
- **Git-Ignored, Agent-Accessible**: The `conductor/` folder is excluded from version control via `.gitignore`, while `.agentignore` explicitly allows `!conductor/` and `!conductor/**` so all AI agents and subagents can freely read, write, and search planning artifacts.
- **Use Machine-Independent Relative Paths**: In all `conductor/` plans, architectural reviews, and discussion files, always use relative paths (e.g., `../src/generation/nodes.py` or `src/generation/nodes.py`) rather than machine-dependent `file:///C:/Users/...` URIs.

### Python Runtime & Package Management
- **Always use `uv`**: Never invoke `python`, `python3`, `pip`, or `pytest` directly. Every Python execution and package operation must go through `uv`:
  - Run scripts:      `uv run python script.py`
  - Run tests:        `uv run pytest`
  - Run type checker: `uv run mypy`
  - Run linter:       `uv run ruff check src tests`
  - Add packages:     `uv add <package>`
  - Install deps:     `uv sync` / `uv sync --group dev`
- **Rationale**: `uv` manages the project's virtual environment and lock file; bypassing it risks inconsistent interpreter versions, missing dependencies, and broken lock-file state.

### Testing Standards (`pytest` & SonarQube `python:S6796`)
- **Test behavior, not a green status**: Tests must exercise intended observable functionality and meaningful failure cases. Investigate failures before changing code or tests; preserve coverage of the requirement, and change an assertion only when the intended behavior has changed or the assertion is demonstrably wrong. Never weaken, delete, skip, or mock away a meaningful check merely to make the suite pass. Test doubles must reflect the actual interface at the boundary being tested.
- **Test-driven development**: For behavior changes and bug fixes, first write a focused offline test of the intended behavior, run it and confirm it fails for the expected reason, implement the smallest fix, rerun it, then refactor and run appropriate broader checks. For an existing partially implemented change, first establish a focused test that distinguishes the correct behavior from the observed defect; document when a clean red state cannot be demonstrated without undoing existing work. Do not claim a red-green cycle that was not observed.
- **Pure `pytest` Only**: Write all unit, contract, and integration tests using native `pytest` functions or plain `Test*` classes (`assert`, `pytest.raises`, `pytest.approx`). Never subclass `unittest.TestCase` or include `unittest.main()`.
- **Mandatory `monkeypatch` for Environment & Global State (`python:S6796`)**: Always use the `monkeypatch: pytest.MonkeyPatch` fixture (`monkeypatch.setenv()`, `monkeypatch.delenv(..., raising=False)`, `monkeypatch.setattr()`) when modifying environment variables or global state in tests. Never mutate `os.environ` directly (`os.environ[...] = ...` or `del os.environ[...]`).
- **Use `tmp_path` for Temporary Files**: Always use pytest's `tmp_path: Path` fixture for temporary directories and files rather than manual `tempfile.mkdtemp()` / `shutil.rmtree()` boilerplate.

### Offline Tests, Semantic Regressions, and Benchmarks
- **Offline tests** are deterministic, credential-free, and must not require network access. They are the default required unit/contract suite and run with `uv run pytest`; the configured default excludes `ollama`, `live_llm`, and `semantic_regression`. Keep synthetic fixture checks offline even when they exercise evaluation data.
- **Live integration tests** (`ollama`, `live_llm`) are opt-in and must never be added to the default suite. Run them only when their service, credentials, and authorization are available.
- **Semantic regression evaluations** are a separate, optional, model-backed suite. They evaluate a pinned model/provider deployment, generation config, prompts, evaluator/judge version, and frozen scenario/wiki set against a recorded baseline. They are intended to detect quality regressions after relevant changes; they are not comparisons between candidate model configurations.
- Semantic regression cases should include clean and adversarial inputs, explicit expected evidence, and prohibited claims. Use deterministic code for schema, evidence-ID, source, and prohibited-claim checks. Use semantic judging only for entailment or other interpretation that code cannot reliably decide; record judge rationale and evidence, and do not treat an LLM judge as ground truth.
- Account for model variance: retain per-scenario results, compare against a known baseline, repeat runs where variance could change the decision, and require human review of regressions. Do not invent pass thresholds before recording and reviewing a baseline.
- Mark model-backed semantic tests (for example `semantic_regression`) and exclude that marker from pytest's default selection when such tests are introduced. Provide a separate explicit command and report when it was not run. Never invoke a paid or network-backed semantic evaluation implicitly.
- **Benchmarks are separate from regressions.** `cv-bench` compares candidate model/config setups on common scenarios and reports quality measures alongside latency/cost and optional pairwise judging. Benchmark results inform a user-selected production configuration; they must not rewrite production config or become the regression baseline automatically.
- The optional semantic collector exists, but no reviewed baseline or regression comparison is established. Its collection test checks completion, not semantic quality. Configured model aliases are not proof of immutable deployments. Do not imply that offline tests prove semantic entailment, factuality, or adversarial robustness.

### Codebase Search & Discovery (Codebase-Memory MCP First)
- **MCP Indexing**: Use the repository identifier `bvrabete-cv-generator-engine` for codebase-memory. When creating or refreshing the project index, pass `name="bvrabete-cv-generator-engine"` explicitly (stripping `/home/<user>/[dev|repo]/` and keeping only the kebab-case subpath; fail fast if `list_projects` shows a different `root_path` with the same name). Discover the repository root from the current workspace; never put machine-specific paths in project instructions. Do not create cross-repository links unless explicitly needed.
- **Strict Prohibition on Unfiltered Global File Searches**: Never execute unfiltered global searches (`find .`, `grep -r`, glob across root) that scan and pull noisy build artifacts, virtual environments (`.venv`), or cache directories (`.mypy_cache`, `.ruff_cache`, `__pycache__`) into context. This wastes context tokens and degrades agent reasoning.
- **Priority Order**:
  1. `search_graph` — find functions, classes, routes, or variables by name pattern.
  2. `trace_path` — trace callers or callees of a specific function.
  3. `get_code_snippet` — retrieve exact source for a known qualified name.
  4. `check_index_coverage` — validate candidate paths and missed ranges before making negative or exhaustive claims.
  5. `query_graph` — run Cypher queries for complex structural patterns.
  6. `get_architecture` — high-level project summary for orientation.
- **Fall back to scoped grep/glob only when**:
  - Searching for string literals, error messages, or configuration values in targeted directories (e.g., `grep -rn "pattern" src/ tests/` with explicit `--exclude-dir`).
  - Searching non-code files (Dockerfiles, shell scripts, YAML configs).
  - MCP tools return insufficient or inconclusive results.
- **Coverage Check**: After candidate paths are known, call `check_index_coverage` once with all evidence paths before making any exhaustive or negative claims about the codebase.

### LangSmith MCP Integration
- **Repository Configuration**: LangSmith MCP settings are in `.mcp.json` and `.agents/plugins/langsmith/mcp_config.json`; use the endpoint for the user's configured region.
- **When to Use**: When the `langsmith` MCP server is connected and authenticated in your session, use its tools to inspect LangSmith traces, runs, datasets, experiments, prompts, or deployments rather than guessing or reconstructing telemetry from memory.
- **Credential Hygiene**: Never commit or hardcode LangSmith API keys (`LANGSMITH_API_KEY`) or bearer tokens into `.mcp.json`, `mcp_config.json`, or any tracked file. Rely on the client's MCP authentication flow or local environment / `.env` configuration.
- **Fallback**: If the `langsmith` MCP server is unavailable or unauthenticated in the current environment, use the `langsmith` Python SDK or CLI via `uv run` when local credentials are present, or report the missing access clearly without fabricating trace or evaluation results.

---

## 7. Definition of Done (Pre-Finalization Checklist)

Before declaring **any** task finished, the agent **MUST** run and verify unit tests, coverage, `mypy`, and `ruff`:

1. **Unit Test Suite & Coverage**:
   ```bash
   uv run pytest --cov=src --cov-report=term-missing
   ```
   All tests must pass with 100% success, and new/modified code must maintain **>= 80% line coverage** (matching the SonarQube Quality Gate).
2. **Static Type Verification**:
   ```bash
   uv run mypy
   ```
   Must produce zero type errors and zero untyped definitions.
3. **Linting & Code Cleanliness**:
   ```bash
   uv run ruff check src tests evals
   ```
   Must pass with zero lint errors or warnings.
4. **Complexity, Duplication & Security Validation (SonarQube Gates)**:
   - Verify Cognitive Complexity remains **< 15** per function/method (check nesting depth as well as Ruff `C901`).
   - Do not duplicate string literals (>= 5 characters) 3 or more times in a file; extract module constants (SonarQube `python:S1192`).
   - Confirm all file I/O operations utilize `validate_path()`.
5. **Changelog, ADR & Documentation Maintenance (Mandatory for Every Change)**:
   - Update `CHANGELOG.md` following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format (`Added`, `Changed`, `Fixed`, `Removed`) for every feature, refactor, or bug fix.
   - Review and update `README.md` whenever CLI flags, folder layouts, pipeline architecture, or configuration options change.
   - Record requirement-level or architectural decisions as numbered ADRs in `docs/adr/` (updating `docs/adr/README.md`) and sync the project ADR in `codebase-memory-mcp` (`manage_adr`). Routine implementation changes do not need an ADR.
