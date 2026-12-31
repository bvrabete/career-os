# CareerOS: Agentic CV Generator

CareerOS is an AI-powered engine designed to generate high-fidelity, ATS-optimized, and professionally tailored CVs. It uses an **Agentic LangGraph Pipeline** fueled by a **Structured Knowledge Graph** (Semantic Database) to synthesize career history into high-impact documents in seconds.

## The Core Value Proposition

1. **Agentic Synthesis**: A multi-node pipeline that simulates a master executive writer and a brutally honest recruiter to tailor your experience to any job description.
2. **Source-Grounded Drafting**: CV generation draws candidate facts from the canonical wiki, validates evidence references for role achievement bullets, and restores each drafted role's title and employment metadata from its cited source record. The check is field-scoped; confidence in other factual fields depends on ongoing validation and evaluation work.
3. **Regional Intelligence**: Dynamic strategies that automatically adjust tone, section order, and formatting for target markets (e.g., EU, USA, UK).

## System Architecture

CareerOS is built on the principle that your career is a dataset, not a static document. It separates **knowledge ingestion** (`kb-init` / `kb-ingest`) from **tailored document generation** (`cv-gen`), connected by the canonical **LLM-Wiki** knowledge graph.

### 1. Knowledge Base Bootstrapping & Ingestion (`kb-init` / `kb-ingest`)

```mermaid
graph TD
    subgraph BOOTSTRAP ["Bootstrapping (kb-init)"]
        B_Helper["_bootstrap_wiki_structure\n(Schema, Mappings, CSS Templates)"]
    end

    subgraph INGESTION ["Wiki Ingestion (kb-ingest)"]
        direction TB
        Raw["Raw Sources\n(PDF / DOCX / MD)"] --> Parser["Parser\n(pypdf / docling)"]
        Parser --> Classifier["Classifier\n(LLM: Classify)"]

        subgraph POLYMORPHIC ["Polymorphic Extraction Branching"]
            direction LR
            Ext_Exp["Experience\n(Roles, Edu, Projects, Patents)"]
            Ext_CL["Cover Letter\n(Target Org, Highlights, Body)"]
            Ext_Supp["Supplemental\n(Performance Review Note)"]
        end

        Classifier -->|experience| Ext_Exp
        Classifier -->|cover_letter| Ext_CL
        Classifier -->|supplemental| Ext_Supp

        Resolver["Resolver\n(Python: Map Aliases)"]
        Ext_Exp --> Resolver
        Ext_CL --> Resolver
        Ext_Supp --> Resolver

        Resolver --> Generator["Generator\n(LLM: Schema Entry)"]
        Generator --> Merger["Merger\n(LLM: Enrich/Create)"]
        Merger --> Validator["Validator\n(Python: Schema/YAML Check)"]
        Validator --> Writer["Writer\n(Python)"]
    end

    subgraph WIKI ["Semantic Database: Knowledge Graph (LLM-Wiki)"]
        direction LR
        Experiences["wiki/experiences/"]
        Skills["wiki/skills/"]
        Education["wiki/education/"]
        Projects["wiki/projects/"]
        Patents["wiki/patents/"]
        Notes["wiki/notes/\n(Performance Reviews)"]
        CoverLetters["wiki/cover-letters/"]
        Strategies["wiki/strategies/"]
    end

    BOOTSTRAP -->|Init Directories| WIKI
    Writer -->|Persist Canonical Records| WIKI
```

### 2. Tailored CV Generation (`cv-gen`)

```mermaid
graph TD
    subgraph WIKI ["Semantic Database: Knowledge Graph (LLM-Wiki)"]
        direction LR
        Experiences["wiki/experiences/"]
        Skills["wiki/skills/"]
        Education["wiki/education/"]
        Projects["wiki/projects/"]
        Patents["wiki/patents/"]
        Notes["wiki/notes/"]
        CoverLetters["wiki/cover-letters/"]
        Strategies["wiki/strategies/"]
    end

    subgraph GENERATION ["CV Generation Pipeline (cv-gen)"]
        direction TB
        JD["Job Description\n(raw .txt or frontmattered .md)"] --> JobAnalyzer["STAGE 1A: JOB ANALYZER\n(JD-only: stated facts,\nleadership balance, inferred context)"]
        JobAnalyzer --> ReqExtractor["STAGE 1B: REQUIREMENT EXTRACTOR\n(Quote-verified requirements,\nBoolean logic & eligibility gates)"]
        ReqExtractor --> StrategySelector["STAGE 1C: STRATEGY SELECTOR\n(Deterministic location, track,\nPositioningBrief & directives)"]
        StrategySelector -->|"Handoff Gate 1:\nstrategy resolved?"| Retriever["RETRIEVAL\n(Lossless canonical experiences,\nlinked case studies, skill-bridge map)"]
        Retriever -->|"Handoff Gate 2:\n>=1 verified req?"| RequirementMapper["REQUIREMENT MAPPING\n(Parallel per-role semantic mapping\nto verified JD requirements)"]
        RequirementMapper --> EvidenceSelector["EVIDENCE SELECTION\n(EarlierCareerPolicy + coverage knapsack,\nsole-evidence protection)"]
        EvidenceSelector --> Drafter["DRAFTING\n(Locked-role DraftNarrativeOutput +\ntyped TailoredLongDraft)"]
        Drafter --> Refiner["REFINER GUARD\n(Check page budget & word/bullet limits)"]
        Refiner -->|"Over budget (up to 2 passes)"| Compressor["FAST COMPRESSOR\n(Bottom-up trim with\nsole-evidence protection)"]
        Compressor --> Refiner
        Refiner -->|"Within budget"| EvidenceCheck["EVIDENCE VALIDATION\n(Role metadata, bullet IDs,\nnumeric entailment, non-role lock-in)"]
        EvidenceCheck --> Auditor["HR / ATS REVIEW (AUDITOR)\n(Advisory critique & checklist)"]
        Auditor -->|"Rewrite required\n(max 1 revision pass)"| Reviser["REVISER\n(Applies audit checklist\nunder locked evidence_ids)"]
        Reviser -->|"Re-check budget, provenance & audit"| Refiner

        FinalCV["Deterministic ATS Formatter\n(Clean Markdown CV Deliverable)"]
        Auditor -->|"Pass or revision limit reached"| FinalCV

        PDF["PDF Compilation\n(WeasyPrint via CSS template)"]
        Word["Word Compilation\n(markdown-it-py AST + python-docx)"]
        FinalCV -->|--generate-pdf| PDF
        FinalCV -->|--generate-docx| Word
    end

    subgraph APPS ["Application Dossiers & CRM"]
        Dossiers["applications/<company>/<date>-<role>/\n(cv.md, jd.md, stage1_analysis.json, hr_review.md, selection_manifest.json, scorecard)"]
        CRM["applications/applications.yaml"]
    end

    WIKI -->|Read Strategy Rules| StrategySelector
    WIKI -->|Read Profile & Career Records| Retriever
    FinalCV -->|Automatic Dossier & CRM Archiving| Dossiers
    Dossiers --> CRM
```

---

## Ingestion Pipeline Key Features

To maintain structural integrity and high ingestion speeds, `kb-ingest` employs:

* **Dual PDF Parsing Strategy**: Digital PDFs are parsed using `pypdf`, preserving exact horizontal alignment of dates and text while reducing processing time by 100x. Scanned PDFs fallback dynamically to OCR via `docling`.
* **Insensitive Entity Matching**: The mapping engine normalizes and slugifies both source organization names and aliases in `mappings.md` to avoid duplicate file creation due to formatting mismatches.
* **Date-Bound Merging**: Unrelated roles at the same company (based on start date discrepancy) are correctly saved into separate time-bound files rather than being merged.
* **Self-Healing YAML Validator**: Auto-cleans inline comments or annotations appended to YAML frontmatter fields by LLMs, ensuring strict parse compliance.

---

## Generation Pipeline Key Features

To ensure a perfectly structured, compact, and compliant CV, the generation pipeline utilizes:

* **Industry-Universal 4-Axis HR Job Architecture**: Classifies any job description (tech or non-tech) into strongly-typed Mercer/WTW/Radford/ESCO dimensions (`career_stream`, `career_level`, `work_mode`, `employment_contract`, `host_country`, `job_family`, `industry_domain`, `employer_archetype`, `parallel_venture_policy`) and matches them dynamically against `<LLM_WIKI_DIR>/wiki/strategies/` frontmatter.
* **Structured Synthesis + Deterministic Final-Stage ATS Renderer**: The drafter and compressor exchange `StructuredCVDocument`; rendering happens after the structured pipeline. Role achievement bullets carry stable evidence IDs derived from their wiki page and text. A deterministic validator blocks export if a role bullet references an unknown ID or its selected wiki record lacks a source file. Role titles and employment metadata are restored from the canonical experience record identified by cited evidence; the final gate rejects subsequent metadata changes. Invalid drafting output stops the run. The current validator covers experience and earlier-career achievement bullets; summary, skills, credentials, and contact-field claim provenance remain future work. The separate HR/ATS review is advisory and does not rewrite the CV. See [Architecture Decision Records](docs/adr/README.md) for the design rationale.
* **Date-Preserving Concurrent-Role Policy & Lossless Active Retrieval (ADR-0012)**: Active retrieval loads all canonical experience records (including same-employer/same-year roles and concurrent ventures) with source-backed `start`/`end` dates untouched; date clamping has been removed, and track frontmatter declares `concurrent_role_policy` (`primary_focus` | `highlight_ventures`).
* **Dynamic 10-Year Boundary Calculation**: Old roles are dynamically determined based on `current_year - 10` (e.g., 2016 or earlier when running in 2026), replacing any hardcoded year limits.
* **Deterministic Programmatic Pre-Grouping**: Multiple historical roles at the same company (e.g., multi-role tenures at the same employer) are programmatically consolidated in Python into a single combined entry *before* any LLM compression or drafting occurs.
* **Nested Grouped Compression**: Consolidated company groups are compressed using a specialized LLM instruction (`compress_grouped_experience.txt`) to produce a beautifully nested Markdown list layout with 1-line impact summaries for each role, guaranteeing a clean and space-efficient timeline under tight page constraints.
* **Multi-Objective Experience Scoring & Selection**: Formulates role selection as a two-stage optimization problem to prevent short contract engagements from overshadowing multi-year institutional leadership:
  * **Stage 1 (Calibrated Value $V_i$)**: Combines multi-factor base relevance (*ATS Keyword Relevance* 50%, *Recency Decay* over 15 years 30%, and *Tenure Duration* up to 3 years 20%) with structural **Employment-Type Multipliers** (e.g., Permanent 1.00, Contract 0.85, Advisory 0.75) and **Org-Culture Alignment Multipliers** (`corporate` vs `startup`).
  * **Stage 2 (Knapsack Budgeting & Detail Allocation)**: Sorts candidates by calibrated value $V_i$ (rather than raw LLM score) and allocates content density across calibrated tiers:
    * *Tier 1 (Expanded STAR Detail, $V_i \ge 0.70$ and $<10$y)*: Full STAR achievements (6–8 bullets).
    * *Tier 2 (Balanced STAR Detail, $0.45 \le V_i < 0.70$ and $<15$y)*: Top 4–7 STAR achievements.
    * *Tier 3 (One-Liner / High-Level Compression, $V_i < 0.45$ or $\ge 15$y)*: Pre-compressed into single-line ATS summaries to guarantee zero chronological gaps without page bloat.

---

## 🚀 Quick Start

### 1. Installation

CareerOS uses `uv` for dependency management. The lock file is pre-resolved for all major platforms (Intel Mac, Apple Silicon, Linux x86_64, Windows), so no extra steps are needed.

```bash
git clone https://github.com/bvrabete/career-os
cd career-os

# Core install — covers cv-gen, doc-gen, ats-audit, kb-cleanup
uv sync

# Add the ingest group only if you plan to run kb-ingest
# (includes docling, pypdf — not needed on macOS 12 / Intel Mac due to build constraints)
uv sync --group ingest
```

> [!NOTE]
> `kb-ingest` depends on `docling`, which requires a native build step that is incompatible with macOS 12 (Monterey) on Intel hardware. All other tools (`cv-gen`, `doc-gen`, `ats-audit`, `kb-cleanup`) work fully on Intel Mac via `uv sync` alone.

### 2. Configuration

Copy the example environment file and add your API keys.

```bash
cp .env.example .env
```

*Required: `OPENAI_API_KEY` for high-fidelity drafting. Local models (Ollama) can be used for supporting steps.*

### 3. Initialize & Bootstrap Your Knowledge Graph

The Knowledge Graph (LLM-Wiki) is fully externalized. You can host it in any directory on your machine by setting the `LLM_WIKI_DIR` env variable or passing the `--wiki-dir` parameter.

To scaffold a new clean Knowledge Base with all schema blueprints, entity mappings, and default stylesheets:

```bash
# Explicitly initialize and scaffold a new wiki directory
uv run kb-init --wiki-dir /path/to/my-external-wiki
```

CareerOS automatically sets up:

* All 14 standard wiki folders (`experiences`, `education`, `projects`, `skills`, `patents`, `notes`, etc.).
* A clean, candidate-anonymous `schema.md` blueprint.
* A clean `mappings.md` template for entity resolving and organization aliases.
* Default styling templates under `<LLM_WIKI_DIR>/templates/` (`base.css`, `executive.css`, `compact.css`).

```bash
# Ingest career history from raw files to your external wiki
uv run kb-ingest --dir /path/to/raw/sources/ --wiki-dir /path/to/my-external-wiki
```

### 4. Generate a Tailored CV

Point the generator at a Job Description text file and specify your external wiki.

#### 🗂️ Zero-Config Default (Highly Recommended)

By default, you do not need to specify an output file! CareerOS automatically archives each application's text/Markdown/JSON dossier in a short, Windows-safe nested company folder (`<LLM_WIKI_DIR>/applications/{company}/{YYYY-MM-DD}-{role}/cv.md`, alongside `jd.md`, `hr_review.md`, `selection_manifest.json`, `audit-scorecard.json`, and `long-matching-draft.json`), logs the run in `<LLM_WIKI_DIR>/applications/applications.yaml`, and exports a clean Markdown CV deliverable to `OUTPUT_DIR` (`ai-generated-cvs/`):

```bash
uv run cv-gen --jd job-descriptions/target_jd.txt --wiki-dir /path/to/my-external-wiki
```

If you append `--generate-pdf` or `--generate-docx`, CareerOS compiles clean PDF or Word (`.docx`) documents exclusively in `OUTPUT_DIR` (or `--out`), keeping binary files out of `<LLM_WIKI_DIR>` and automatically stripping YAML tracking frontmatter.

To migrate legacy flat `applications/` folders or `wiki/synthesis/` files into the nested `applications/{company}/{YYYY-MM-DD}-{role}/cv.md` layout:

```bash
uv run kb-cleanup --wiki-dir /path/to/my-external-wiki --migrate-applications --dry-run
uv run kb-cleanup --wiki-dir /path/to/my-external-wiki --migrate-applications

# Non-destructively sync schema.md and strategy frontmatter (locations/tracks) in an existing vault
uv run kb-cleanup --wiki-dir /path/to/my-external-wiki --sync-schema --dry-run
uv run kb-cleanup --wiki-dir /path/to/my-external-wiki --sync-schema
```

#### 💾 Custom File Output & Theming

If you want to write a clean Markdown CV to a specific file outside of your LLM-Wiki, pass the `--out` parameter along with styling themes:

```bash
uv run cv-gen --jd job-descriptions/target_jd.txt --out outputs/My_Tailored_CV.md --wiki-dir /path/to/my-external-wiki --generate-pdf --generate-docx --template executive
```

*(When `--out` is specified, the clean CV deliverables—`.md`, plus `.docx`/`.pdf` if requested—are written to `--out`, while the full text/Markdown/JSON tracking dossier (`cv.md`, `jd.md`, `hr_review.md`, `selection_manifest.json`, `audit-scorecard.json`, `long-matching-draft.json`) is archived under `<LLM_WIKI_DIR>/applications/`.)*

### 5. Advanced CLI Strategy, PDF & Word Compilation

The generation pipeline supports direct override of region strategy selection, theme selection, and automatic production-ready document compilation:

* `--strategy <slug>`: Force-bypasses the analyzer LLM's target region inference and enforces the specified regional strategy (e.g. `ireland`, `emea`, `nl_modern`).
* `--template <theme>`: Selects the visual layout theme (`base`, `executive`, `compact`, or a custom `.css` file path). Applies to both PDF and Word (`.docx`) output.
* `--interactive`: Deprecated. HR/ATS findings are saved as advisory critique; they no longer pause generation or loop back to drafting.
* `--generate-pdf`: Compiles a beautifully styled PDF directly from the final tailored markdown using the designated stylesheet via WeasyPrint.
* `--generate-docx`: Compiles a Workday/ATS-compliant Word document (`.docx`) from the final tailored markdown using `markdown-it-py` (CommonMark AST) + `python-docx` with semantic Word `Heading 1`–`Heading 4` styles and strict 7-bit ASCII sanitization (100% OS-independent, requiring zero external system binaries).

### 6. Standalone Document Compiler (`doc-gen`)

If you have already generated and customized a Markdown CV (`.md`) file, you can convert it directly to PDF or Microsoft Word (`.docx`) format at any time with theme support:

```bash
# Compile to Microsoft Word (DOCX) using the executive theme
uv run doc-gen --input ai-generated-cvs/my_cv.md --format docx --template executive

# Compile to styled PDF using the compact (1-page) theme
uv run doc-gen --input ai-generated-cvs/my_cv.md --format pdf --template compact
```

### 7. Standalone ATS Parser Auditor (`ats-audit`)

Run an independent, commercial-grade resume-parsing audit against your compiled resume using the real-world **Affinda API**. This tool uploads your document, programmatically indexes it in an isolated testing search database, extracts technical keywords, parses the chronological timeline, and requests a live native machine-learning match score against a target Job Description.

> [!TIP]
> Commercial ATS parsers are highly layout-dependent. Always convert your Markdown CV to a PDF or Microsoft Word (`.docx`) document first using `doc-gen` before auditing it to ensure perfect chronological segmentation and high extraction rates!

```bash
uv run ats-audit \
  --resume ai-generated-cvs/jumbo_tech_lead_cv_enhanced.docx \
  --jd job-descriptions/target_jd.txt \
  --out ai-generated-cvs/affinda_ats_report.md
```

The tool generates a detailed Markdown scorecard (`affinda_ats_report.md`) outlining contact extraction, matched/missed skills, and the full parsed work experience timeline exactly as a corporate recruiter would see it in their internal software.

### 8. Multi-Model / Multi-Config Benchmark CLI (`cv-bench`)

Compare multiple model configs (e.g., `config.gemini.yaml`, `config.openai.yaml`, `config.adversarial-cloud.yaml`) on the same Job Description and wiki, measuring deterministic ATS/Workday metrics, latency, JD keyword coverage, and optional blind pairwise judging:

```bash
uv run cv-bench \
  --jd job-descriptions/target_jd.txt \
  --configs config.gemini.yaml config.openai.yaml config.adversarial-cloud.yaml \
  --wiki-dir /path/to/my-external-wiki \
  --judge-config config.adversarial-cloud.yaml
```

### 9. Wiki Maintenance & Cleanup CLI (`kb-cleanup`)

`kb-cleanup` is **safe by default**: running it without an explicit action flag prints `--help` and exits without modifying files or invoking an LLM. Append `--dry-run` to preview any action before writing changes.

| Flag | Mode | Description |
| :--- | :---: | :--- |
| `--wiki-dir <path>` | Common | Path to external `llm-wiki` vault (defaults to `PATHS.WIKI_DIR` in `config.yaml`). |
| `--dry-run` | Common | Preview changes without modifying any files on disk. |
| `--sync-schema` | Zero-LLM | Non-destructively sync `schema.md` and upgrade `wiki/strategies/` frontmatter (`regions`, `aliases`, `career_stream`, `earlier_career_policy`, ASCII hygiene) while preserving custom prose. |
| `--normalize-frontmatter` | Zero-LLM | Normalize YAML frontmatter fields, `[[wikilink]]` quoting, and entity stubs across the vault. |
| `--migrate-applications` | Zero-LLM | Migrate legacy flat `applications/` folders and `wiki/synthesis/` files into nested `applications/{company}/{YYYY-MM-DD}-{role}/cv.md` dossiers. |
| `--sync-case-studies` | Zero-LLM | Link `wiki/case-studies/*.md` into their parent experience files. |
| `--generate-catalog` | Zero-LLM | Rebuild the root `catalog.json` wiki index. |
| `--extract-voice` | Zero-LLM | Refresh `wiki/voice/my-voice.md`. |
| `--consolidate-experiences` | **LLM** | Explicit opt-in: uses `STEPS.INGESTION_MERGE` to re-partition H3 headings and deduplicate overlapping bullets across `wiki/experiences/*.md` (creates `experiences_backup/` first). |

```bash
# Preview and apply non-destructive schema & strategy frontmatter sync (Zero-LLM)
uv run kb-cleanup --wiki-dir /path/to/my-external-wiki --sync-schema --dry-run
uv run kb-cleanup --wiki-dir /path/to/my-external-wiki --sync-schema

# Explicit opt-in for LLM-powered experience deduplication (creates backup first)
uv run kb-cleanup --wiki-dir /path/to/my-external-wiki --consolidate-experiences --dry-run

# Audit and migrate wiki strategy frontmatter (prints exact diffs in --dry-run; never infers missing policy keys)
uv run kb-fix --wiki-dir /path/to/my-external-wiki --dry-run --non-interactive
uv run kb-fix --wiki-dir /path/to/my-external-wiki

# Run Stage 1A / 1B / 1C review steps into immutable run folders with verbatim prompt snapshots (zero changes to cv-gen)
uv run stage1-review --jd jd/target-role.md --step 1a --tag v1-base
uv run stage1-review --jd jd/target-role.md --step 1b --tag v2-prompt-edit
uv run stage1-review --jd jd/target-role.md --step 1c --tag m2              # 0-token deterministic strategy selection
uv run stage1-review --jd jd/target-role.md --step 1c --strategy nl --track executive
uv run stage1-review --jd jd/target-role.md --step all --tag full-stage1
uv run stage1-review --from-step1a conductor/stage1-runs/target-role/runs/<run-id>/1a_job_analysis.json
uv run stage1-review --diff conductor/stage1-runs/target-role/runs/<run-a> conductor/stage1-runs/target-role/runs/<run-b>
```

### 10. HR / ATS Review Triage CLI (`hr-review-triage`)

Collects all `hr_review.md` and `audit-scorecard.json` files under `<LLM_WIKI_DIR>/applications/`, classifies findings into **wiki content gaps** (pinpointing which `wiki/experiences/*.md` file needs rewriting), **code/pipeline issues**, and **genuine JD gaps**, and synthesizes actionable recommendations for `kb-ingest`:

```bash
# Deterministic (zero-LLM) triage across the last 30 days (default)
uv run hr-review-triage --wiki-dir /path/to/my-external-wiki

# Scan all historical reviews, or optionally enable LLM classification
uv run hr-review-triage --wiki-dir /path/to/my-external-wiki --all
uv run hr-review-triage --wiki-dir /path/to/my-external-wiki --days 30 --llm
```

The report is written to `<LLM_WIKI_DIR>/applications/hr-review-triage-report.md` (or `--out <path>`).

---

## ⚙️ Model & Pipeline Configuration (`config.yaml`)

CareerOS features a fully programmable model-routing architecture defined in `config.yaml`. You can customize which LLM (local Ollama, Google Gemini, or OpenAI) handles each node of the ingestion and generation pipelines.

### 💻 Local Ollama Installation & Setup

To run local models, you must first install Ollama:

1. **Download & Install**: Visit [Ollama's Official Website](https://ollama.com) or install directly on Linux/macOS via terminal:

   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ```

2. **Start the Server**: Ensure the Ollama server is running locally (by default it runs on `http://localhost:11434`).
3. **Pull the Required Models**: Run the following commands to pull the exact models used in the active configuration:

   ```bash
   # General fast operations, scoring, and classification (8B parameters)
   ollama pull llama3.1:8b

   # Light, ultra-fast intent analyzer and parser (7B parameters)
   ollama pull qwen2.5:7b
   ```

---

### 🎨 Available Configuration Templates

We provide several predefined configurations tailored for different hardware setups:

1. **`config.yaml` (Active Configuration)**:
   The active configuration file loaded by CareerOS.
2. **`config.openai.yaml` (Pure OpenAI-Assisted)**:
   Runs exclusively via OpenAI API using `gpt-6-luna` for lightweight tasks and `gpt-6.1-terra` for high-reasoning drafting, audit, and ingestion tasks.
3. **`config.gemini.yaml` (Pure Google Gemini)**:
   Runs exclusively via Gemini API using `gemini-2.5-flash` and `gemini-2.5-pro`.
4. **`config.low-vram-local.yaml` (Low VRAM Local-First)**:
   Optimized specifically to run **100% on GPU under 6GB VRAM** using `llama3.1:8b` and `qwen2.5:7b`, with heavy drafting offloaded to cloud API.
5. **`config.hybrid-openai.yaml` (Cloud-Assisted OpenAI Hybrid)**:
   Pairs local Ollama models with OpenAI APIs for intensive parsing, drafting, and deduplication tasks.
6. **`config.hybrid-gemini.yaml` (Cloud-Assisted Gemini Hybrid)**:
   Pairs local Ollama models with Google Gemini APIs for drafting and schema-extraction tasks.
7. **`config.local-heavy.yaml` (High-End Local)**:
   Utilizes high-parameter local models (`qwen2.5:14b` and `gemma2:27b`) for local matching and generation (recommended for 16GB+ VRAM).

*To activate an alternative setup, simply copy your chosen template to `config.yaml` (e.g., `cp config.openai.yaml config.yaml`).*

---

### 🎯 Multi-Objective Scoring Configuration (`SCORING`)

CareerOS centralizes all experience scoring parameters in `config.yaml` under `SCORING:`:

```yaml
SCORING:
  FACTORS:
    ATS_SCORE: 0.50          # Keyword relevance weight
    RECENCY: 0.30            # Recency decay weight
    DURATION: 0.20           # Tenure duration weight
  DURATION_CAP_YEARS: 3.0    # Duration saturation cap
  RECENCY_HORIZON_YEARS: 15.0 # Horizon for linear recency decay

  EMPLOYMENT_TYPE_MULTIPLIERS:
    Permanent: 1.00
    Startup / Co-Founder: 1.00
    Contract: 0.85           # Discounts short-term contract gigs
    Advisory: 0.75

  CULTURE_MULTIPLIERS:
    corporate:
      Permanent: 1.00
      Contract: 1.00
      Startup / Co-Founder: 0.80 # De-emphasizes startup roles for corporate targets
      Advisory: 0.85
    startup:
      Permanent: 1.00
      Contract: 1.00
      Startup / Co-Founder: 1.10 # Boosts entrepreneurial roles for startup targets
      Advisory: 1.00

  TIERS:
    TIER_1_EXPANDED: 0.70       # Expanded STAR achievements (6-8 bullets)
    TIER_2_BALANCED: 0.45       # Balanced STAR achievements (4-7 bullets)
    TIER_3_COMPRESSED: 0.30     # One-liner ATS summary compression
```

#### Track Frontmatter Overrides

Any career track strategy file under `<LLM_WIKI_DIR>/wiki/strategies/tracks/<track>.md` can declare its universal `career_stream` and target `org_culture`:

```yaml
---
type: strategy-track
title: "Executive Leadership Track"
career_stream: executive # professional_ic | people_management | executive | operations_support
org_culture: corporate   # or 'startup'
---
```

---

## 🧪 Testing & Continuous Integration (CI)

CareerOS uses offline tests for ingestion, retrieval, scoring, and drafting. The intended testing approach and its limits are described in [docs/testing-approach.md](docs/testing-approach.md).

### Running Tests Locally

You can run the unit test suite locally using `uv`:

```bash
uv run pytest
```

The separate synthetic pipeline evaluation fixture lives in `evals/fixtures/fictional_llm_wiki/`; it contains only invented career data. Run its deterministic checks with:

```bash
uv run pytest evals/tests/test_fictional_profile_eval.py
```

The current checks cover source parsing, exact achievement retention, stable evidence references, support mapping and deterministic selection against manually labeled relevant claims plus one distractor, role-bullet provenance, and compression-manifest accounting for retained, combined, and omitted claims. They verify evidence-reference integrity, not semantic entailment; they do not measure model-based retrieval quality or establish prompt-injection resistance. The fixture also records adversarial scenarios for future model-backed drafting and broader factuality evaluations.

Compression validation currently rejects duplicate role bullet text because the manifest identifies claims by text and cannot unambiguously distinguish identical claims. This is a conservative integrity check until the manifest carries distinct claim identities.

An optional API-backed semantic collection run is available separately. It uses the generation and judge configurations under `evals/configs/`, with OpenAI generation and Gemini 4 Neon (`medium`) judging. Some configured model names are aliases; immutable deployment pinning has not yet been verified for all steps. It runs only the clean and adversarial-JD scenarios, writes a reviewable report under the ignored `evals/results/` directory, and requires explicit opt-in:

```bash
CAREEROS_RUN_SEMANTIC_REGRESSION=1 uv run pytest -m semantic_regression evals/tests/test_semantic_regression.py
```

Set `OPENAI_API_KEY` and `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) before running it. The initial mode collects judgments for human review; it does not create or replace a regression baseline. Do not treat judge results as ground truth.

### GitHub Actions CI Pipeline

A GitHub Actions CI workflow is configured in `.github/workflows/pr-pipeline.yml`. It runs automatically on every `push` and `pull_request` to the `main` or `master` branches, performing the following steps:

1. Checks out the repository.
2. Installs `uv` using the official `astral-sh/setup-uv` action with dependency caching enabled.
3. Sets up a Python 3.12 environment.
4. Syncs project dependencies.
5. Runs the unit test suite to verify pipeline nodes, regex word boundary matching, few-shot retrieval, and skill-bridging logic.

### 🚫 Preventing PR Merges on Test Failure

To enforce high quality standards and prevent merging buggy code or unverified changes, configure branch protection rules in GitHub:

1. Go to your repository on GitHub.
2. Navigate to **Settings** -> **Branches**.
3. Under **Branch protection rules**, click **Add branch protection rule** (or edit your existing rule for `main`/`master`).
4. Set the **Branch name pattern** to `main` (or your default branch name).
5. Check **Require status checks to pass before merging**.
6. In the search box, select the **Unit Tests & Coverage**, **Ruff Lint Checks**, and **Mypy Type Verification** checks as required status checks.
7. Click **Create** or **Save changes** at the bottom of the page.

Now, GitHub will block any Pull Request from merging unless all unit tests pass successfully.

---

## 🧠 The Semantic Database (LLM-Wiki Graph)

CareerOS treats your professional history as a queryable graph. By defining the `LLM_WIKI_DIR` environment variable, your database is decoupled from this engine, allowing you to run it against multiple independent career graphs safely.

### Structured Vault Layout (under `<LLM_WIKI_DIR>/`)

* **Vault Root**: `schema.md`, `mappings.md`, `purpose.md`, `log.md`, `catalog.json`, `templates/*.css`, and `applications/` (`applications.yaml` CRM registry + nested `{company}/{YYYY-MM-DD}-{role}/cv.md` dossiers).
* **Canonical Knowledge Graph (`<LLM_WIKI_DIR>/wiki/`)**:
  1. **Experiences (`wiki/experiences/`)**: Canonical, structured records of professional roles (The Source of Truth).
  2. **Projects & Patents (`wiki/projects/`, `wiki/patents/`)**: Standalone, reusable accomplishments, cross-linked back to experiences via frontmatter (e.g., `organization: "[[acme-corp]]"`).
  3. **Skills & Languages (`wiki/skills/`, `wiki/languages/`)**: Deep capabilities and spoken languages, referencing specific experience nodes where they were demonstrated.
  4. **Strategies (`wiki/strategies/locations/`, `wiki/strategies/tracks/`)**: Regional tailoring profiles and career track rules dynamically matched via YAML frontmatter.
  5. **Notes & Voice (`wiki/notes/`, `wiki/voice/`)**: Peer praise, performance reviews (`tags: ["performance-review"]`), and personal style guides (`my-voice.md`).
  6. **Cover Letters (`wiki/cover-letters/`)**: Historical applications archived for style and tone consistency.

### 🌐 Visualizing Your Knowledge Graph

CareerOS adheres strictly to **Andrej Karpathy's LLM-Wiki standard** (100% plain Markdown + YAML frontmatter + `[[wikilinks]]`). You can open and visualize your graph interchangeably using:

* **VS Code / Cursor (Foam)**: In-editor interactive graph view and link autocompletion.
* **Logseq**: 100% open-source privacy-first local desktop outliner.
* **Obsidian**: Interactive 2D/3D knowledge graph with pre-configured semantic color coding.
* **Quartz**: Fast browser-based local web portal.

For quick setup steps and color coding schemes, see [docs/visualization-guide.md](docs/visualization-guide.md).

---

## 🎨 PDF & Stylesheet Customization

Decoupling the styles from the engine allows you to fully customize CV formatting for different industries or aesthetics.

### How Stylesheets are Bootstrapped

During directory initialization, standard CSS styles (`base.css`, `emea_tech.css`, `nl_modern.css`) are automatically copied into `<LLM_WIKI_DIR>/templates/`.

* Because `<LLM_WIKI_DIR>/templates/` resides one level up from `wiki/`, it is completely ignored by the `kb-ingest` pipeline.
* You can freely edit, rename, or add new `.css` files directly in `<LLM_WIKI_DIR>/templates/`.

### Linking Styles to Regional Strategies

To apply a stylesheet to a regional profile, add the `pdf_template` attribute in the YAML frontmatter of your **Strategy Page** (e.g., `wiki/strategies/strategy-emea.md`):

```yaml
---
type: strategy
title: "EMEA Strategy"
region: [Ireland, Netherlands, Germany, USA]
pdf_template: "emea_tech.css"  # resolved directly to <LLM_WIKI_DIR>/templates/emea_tech.css
---
```

When you compile a CV with PDF generation enabled (`--generate-pdf`), the engine will automatically resolve the style name, searching:

1. Directly under `<LLM_WIKI_DIR>/`
2. Under your external `<LLM_WIKI_DIR>/templates/` (ideal for user customizations)
3. Under the engine repository's fallback `templates/` folder (standard templates)

---

## 🛠️ Generator Node Roles

* **Analyzer:** Deconstructs the JD to identify the target persona, target organization, and region.
* **Retriever:** Scans the Knowledge Graph, ranks relevant entries, and loads strategy rules.
  * *Programmatic Pre-Grouping:* Programmatically identifies historical experiences (starting <= `current_year - 10`) belonging to the same organization, and merges them into a combined company entry to prevent redundant flat listings.
  * *Nested Grouped Compression:* Compresses merged historical experiences using a specialized LLM node and a prompt designed for tight nesting, rendering a clean, multi-role indented timeline with single-line impact statements.
* **Drafter:** A high-fidelity executive writer that applies acronym expansion, aggressive quantification, and regional profile tailoring.
* **Refiner:** Validates document density and page limits, checking length constraints and adjusting formatting if necessary to guarantee professional layout presentation.
* **Evidence Validator:** Checks that every experience and earlier-career achievement bullet cites selected evidence IDs backed by a wiki reference and raw source file. Export fails on a missing or invalid citation.
* **HR/ATS Reviewer:** Acts as a **Brutally Honest Senior Recruiter**, evaluating positioning, JD fit, and style. The full critique is advisory and written to `hr_review.md` and `audit-scorecard.json` in the application dossier.

---

## 💡 Background & Motivation

CareerOS was created to solve the "Tailoring Paradox": the more experience you have (e.g., 20+ years), the harder it is to surgically compress that history into a high-impact, 2-page document for a specific role. By moving from static documents to a **Semantic Database**, we enable an AI agent to perform this synthesis with a level of precision and speed that is impossible for humans.
