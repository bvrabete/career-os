# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- Added Stage 1 Step 3 (`node_strategy_selector`) with strict fail-fast Pydantic contracts (`StrategyCandidate`, `PositioningBrief`, `StrategyDirectives`, `StrategyDecision`) in `src/schemas/strategy_models.py` and pure, deterministic, zero-raw-JD-read strategy loaders, job-specific `1a -> 1b -> 1c` positioning (`job_core_priorities`, `job_preferred_differentiators`, `eligibility_gates` from quote-verified Step 1B requirements + single `secondary_track`), and selection rules (`L0`-`L3`, `T0`-`T3`, `V1`-`V3`, `unmatched_locations` tracking & warnings, declared vs. effective directives, verbatim body instructions + policy-conflict detection, and frontmatter-driven `concurrent_role_policy`) in `src/generation/strategy_loaders.py`, `src/generation/strategy_positioning.py`, and `src/generation/strategy_selection.py`.
- Removed date-clamping mutations (`_clamp_content_dates`, `_clamp_venture_to_corporate_gap`) from `src/generation/grouping.py` and removed pre-matching timeline omission from active retrieval (`src/generation/node_helpers.py`) so all canonical roles and linked case studies are loaded losslessly with source-backed dates intact (deferring manifest-recorded concurrent-role omission accounting to Stage 2 `evidence_selector`); added explicit `page_limit_mode`, `section_order`, and `concurrent_role_policy` support across `kb-fix` and `llm-wiki.template/wiki/strategies/`.
- Added standalone `uv run stage1-review` CLI (`src/tools/stage1_review.py`, `src/tools/stage1_review_render.py`) with immutable timestamped + prompt-hash run folders (`runs/<ts>_<step>[_<tag>]_p-<hash>/`), verbatim `prompts/*.txt` snapshots, `latest.json` pointer tracking, `parent_step1a_json` lineage, `--step 1a|1b|1c|both|all`, `--strategy`/`--track` overrides, and `--diff` comparison without touching the production generator.
- Added `uv run kb-fix` (`src/kb_fix.py`) to audit and migrate strategy YAML frontmatter with `--dry-run` unified diffs, interactive prompts for missing policy keys (`max_pages`, `pdf_template`, `is_fallback`, `org_culture`, `career_stream`, `career_levels`), matching-affecting `aliases` review, and explicit writeability reporting.
- Added strict Stage 1 Pydantic contracts (`StatedJobFacts`, `LeadershipAssessment`, `InferredJobContext`, `JobAnalysis`, and traceable `RequirementMapping`) in `src/schemas/analysis_models.py`, dedicated single-responsibility nodes (`node_job_analyzer`, `node_requirement_extractor`, `verify_requirement_traceability`) in `src/generation/analysis_nodes.py`, `get_step_config_summary` in `src/kb_config.py`, and dedicated `STEPS.REQUIREMENT_EXTRACTION` bindings across all config YAML files.
- Added `Separation of Duties & Pipeline Node Boundaries` governance rules to `AGENTS.md`.
- Added a focused notebook walkthrough for inspecting one role, linked case studies, mapping input, and requirement support.

### Fixed
- Fixed weak-support requirement shadowing in `src/generation/evidence_selection.py` (`direct_coverage_counts` + `_has_direct_keyword_hit`) so direct JD-keyword evidence is not dropped under per-role bullet caps, and surfaced `VERIFIED JD-MATCHED SKILLS` into `node_drafter` / `node_reviser` in `src/generation/drafter.py`.
- Deterministically replaced banned AI buzzwords (`Spearheaded`, `Orchestrated`, `Synergized`) with direct action verbs in `src/generation/cv_renderer.py` so raw wiki phrasing never triggers `audit_checks` rejections.
- Fixed `_extract_role_sort_key` in `src/generation/cv_renderer.py` to sort work experience by `(start_year, start_month, is_present, end_year)` so ongoing earlier-started roles (e.g. `May 2020 - Present`) do not sort ahead of newer roles (`2023`, `2021`).
- Fixed numeric range unit shorthand entailment (e.g., `94.1%-97.5%` vs. `94.1-97.5%`) in `src/generation/claim_validation.py` and non-experience asset provenance fallback (`link`/`url`/`repo`) in `src/generation/evidence_mapping.py` and `validate_selected_evidence_catalog`.
- Fixed PDF cuddled bullet lists and `snake_case` underscore preservation by enabling `"cuddled-lists"` and `"code-friendly"` in `src/pdf_generator.py`.
- Fixed redundant `at <Organization>` title suffix stripping and ISO `YYYY-MM` start-month reverse-chronological sorting for concurrent roles in `src/generation/cv_renderer.py`, plus missing `aliases`, `is_fallback`, and `earlier_career_policy` frontmatter in `llm-wiki.template/wiki/strategies/locations/global-remote.md`.
- Fixed `node_compressor` and `node_refiner` / `node_auditor` edge cases in `src/generation/nodes.py` and `src/generation/node_helpers.py`.
- Preserve nested evidence ID arrays when cleaning wiki links from structured draft output.
- Propagate strategy discovery and lookup errors and reject invalid experience dates rather than treating them as current dates.
- Reject ambiguous duplicate compression claims, invalid structured summaries, malformed wiki or strategy YAML frontmatter, and read failures for existing education, language, voice, company, person, or linked sources.
- Propagate skill-bridging failures and disable automatic CV graph, drafter correction, and model-provider retries to make failures visible without extra model calls.
- Preserve source role identity in long drafts, reject altered role metadata at the final gate, and count exact positive keyword mentions as supporting relevance while filtering nearby negations.
- Stop on failed experience scoring, missing explicit configuration, or unreadable retrieved sources and selected strategies instead of silently substituting empty results.
- Surface analyzer, structured model, requirement mapping, drafting, and retrieval compression failures instead of substituting guessed outputs or another drafting model. Reject malformed selector inputs.
- Restored CV role titles and employment metadata from canonical experience records identified by selected evidence IDs; the final evidence gate now rejects changes to that metadata.
- Routed OpenAI structured outputs through JSON mode to avoid the non-strict function-tool auto-parsing failure observed in semantic evaluation traces; typed requirement outputs now reject unknown fields.

### Changed
- Updated `src/prompts/cv_gen/analyzer.txt`, `src/prompts/cv_gen/requirement_mapper.txt`, `src/schemas/analysis_models.py`, and `src/generation/analysis_nodes.py` (Stage 1 v2-v4): added 6-value `LeadershipAssessment.role_balance`, `has_direct_reports="inferred_yes"`, `StatedJobFacts.unnamed_employer_descriptor`, `generic_profile` / `confidential_employer` posting types, validated Boolean `match_logic` (`all | any | mixed | unspecified`) + `alternatives` + structured `caveat`, multi-passage `additional_source_texts` quote verification, separate quote-verified `eligibility_constraints`, cross-section requirement deduplication, strict JD-only grounding (no world-knowledge leakage), and deterministic archive slugging (`employer -> agency -> generic -> confidential-employer`) with generic CV archiving under `wiki/synthesis/generic/` (skipping CRM `applications.yaml`).
- Replaced `ipywidgets` handlers in Cells `0`, `1a`, and `1b` of `notebooks/CV_Step_By_Step_Playground.ipynb` with plain Python cells sharing `src/tools/stage1_review.py` per-step JSON/Markdown persistence (`1a_job_analysis.json` -> `1b_requirements.json`).
- Updated `notebooks/CV_Step_By_Step_Playground.ipynb` and `notebooks/CV_Generator_UI.ipynb` to match the current LangGraph pipeline (`node_requirement_mapper`, `node_evidence_selector`, `node_evidence_validator`, `node_reviser`, `Command` routing, and `ats_scorecard` fields).
- Reduced McCabe cyclomatic complexity (`C901 <= 15`) across `src/generation/evidence_mapping.py`, `src/generation/skills_helper.py`, `src/generation/strategy.py`, `src/ingestion/bootstrapping.py`, and `src/kb_cleanup.py`, and updated `AGENTS.md` to require running `pytest`, `mypy`, and `ruff` before declaring any task finished.
- Switched default DOCX theme font family from `Calibri` to `Arial` in `src/docx_generator.py` and updated `llm-wiki.template/templates/` CSS (`base.css`, `compact.css`, `executive.css`) to prioritize `Arial`.
- Replaced linear word-count division with `math.sqrt(words / 25.0)` sub-linear density scaling in `src/generation/evidence_selection.py`, added `professional_ic` evidence calibration, and activated `is_old_role` classification (`EarlierCareerPolicy`) in `_build_tailored_long_draft()`.
- Passed `languages_entries` (`Verified Candidate Languages`) into `node_auditor` and aligned `src/prompts/cv_gen/auditor.txt` with `src/generation/cv_renderer.py` on `## Earlier Career` and employment-type suffixes.
- Excluded `## Narrative & Reflections` from factual work experience evidence bundles in `src/generation/retrieval.py` while preserving `## Context & Narrative` for tone alignment.
- Canonicalized `employment_type` normalization via shared `_normalize_employment_type` across `src/generation/evidence_mapping.py`, `src/generation/claim_validation.py`, `src/generation/cv_renderer.py`, `src/generation/selection_nodes.py`, and `src/kb_cleanup.py`.
- Aligned the testing strategy and coding-agent instructions with test-driven development, fail-fast model handling, and the current semantic evaluation status.
- Updated LangChain, LangChain Core, LangGraph, LangSmith, and active model-provider integrations as one coordinated dependency refresh; tightened their compatible major-version ranges. Removed unused `langchain-community` and `langchain-docling` requirements, plus the redundant direct Transformers declaration. Transformers remains available transitively for optional Docling ingestion.

### Added
- Added standalone `hr-review-triage` CLI (`src/tools/hr_review_triage.py`, `src/schemas/triage_models.py`, `src/prompts/tools/review_triage.txt`) to collect `hr_review.md` and `audit-scorecard.json` dossiers, classify findings into `wiki_content`, `code_pipeline`, and `jd_gap`, pinpoint `wiki/experiences/*.md` rewrite targets, and generate `kb-ingest` recommendations.
- Added a bounded 1-pass `node_reviser` (`src/generation/drafter.py`, `src/prompts/cv_gen/reviser.txt`, `src/generation/graph.py`) routed from `node_auditor` when `audit_revision_count < 1` and actionable feedback or a failed audit occurs, re-running `refiner` and `evidence_validator` under locked `evidence_id`s before the final audit.
- Added strategy-driven `section_order` and `language_locale` (`en-US` / `en-GB`) parsing in `RegionalStrategy` (`src/generation/state.py`, `src/generation/strategy.py`, `llm-wiki.template/wiki/strategies/locations/*.md`) and section-order rendering in `src/generation/cv_renderer.py`.
- Added per-role bullet caps (`max_bullets_primary_role`, `max_bullets_secondary_role`) and recent-role timeline continuity retention in `src/generation/evidence_selection.py` and `src/generation/selection_nodes.py`.
- Added pure O(N) STAR-block coalescing (`Action` + `Result` merged, `Situation`/`Task` skipped) and internal Obsidian annotation cleanup (`*(Case studies: ...)*`, `[Delivered]`, `Result:`) in `src/generation/star_cleaning.py` and `src/generation/evidence_mapping.py`.
- Added GPT-6 model family support (`REASONING_EFFORT` in `StepModelConfig` and `src/kb_config.py`, omitting `temperature` when reasoning is active) and updated OpenAI preset configurations (`config.openai.yaml`, `config.hybrid-openai.yaml`, `config.adversarial-cloud.yaml`, `evals/configs/semantic-generation.yaml`) to `gpt-6-luna` and `gpt-6.1-terra`.
- Added typed `EducationItem` and `LanguageItem` structures in `StructuredCVDocument`, deterministic reverse-chronological sorting of work experiences, and canonical `MMM YYYY` date formatting in `src/generation/cv_renderer.py`.
- Normalized job descriptions into frontmattered Markdown (`jd.md` in application dossiers and `<cv-name>_jd.md` beside exported CVs) with structured YAML metadata, extracted requirements, and verbatim `## Raw Job Description` archival; `cv-gen` automatically extracts distilled sections when given a frontmattered `.md` JD.
- Added locked-role `DraftNarrativeOutput` drafting keyed by `evidence_id` when `TailoredLongDraft` is present, preventing the drafter LLM from inventing unbacked role bullets from the job description.
- Added deterministic numeric factual entailment checks and non-role project/patent provenance validation in `node_evidence_validator`.
- Added parallel per-role semantic requirement mapping (`map_roles_to_requirements`) and lossless raw canonical retrieval (`retrieve_raw_experiences`), retiring pre-selection bullet dropping and LLM compression from `node_retriever`.
- Added sole-requirement evidence protection (`sole_support_evidence_ids`) in `node_evidence_selector` / `node_compressor` and explicit `budget_overflow_warning` reporting in `node_refiner`.
- Added identity-keyed compression manifest validation supporting identical bullet text across distinct roles when disambiguated by `evidence_ids`.
- Configured the remote `langsmith` MCP server (`https://api.smith.langchain.com/mcp`) in `.mcp.json` and `.agents/plugins/langsmith/` with generic agent usage instructions in `AGENTS.md`.
- Added a deterministic fictional-profile ingestion fidelity check that detects omitted, duplicated, or added experience achievements relative to the raw source.
- Added a privacy-safe fictional LLM-Wiki snapshot and offline evaluation cases for source parsing, stable evidence references, labeled relevant-evidence support-mapping recall, deterministic relevant-evidence selection versus a distractor, role-bullet provenance, and compression accounting/evidence preservation for retained, combined, and omitted claims. Adversarial JD/source samples define future model-backed prompt-injection regression coverage.
- Added an explicitly opt-in API-backed semantic evaluation collector with pinned OpenAI generation and Gemini 4 Neon (`medium`) judge configs, claim-level evidence verdicts, reproducibility metadata, and a human-review report. Its collection mode does not establish a regression baseline.
- Added stable evidence identifiers with wiki record/source-file references for selected experience, project, patent, case-study, and note evidence. CV role bullets now carry evidence IDs, and a validation node checks their references before the advisory HR/ATS review and export.
- Added an auditable compression manifest for retained, combined, and omitted role bullets. Structured drafting now fails on Markdown-only output, deterministic bullet slicing is removed, and the compressor no longer silently substitutes the `REFINEMENT` model for `COMPRESSION`.
- Persisted the full HR/ATS critique in the context dossier and as `<cv-name>_hr_review.md` beside the generated CV. The review is advisory and no longer loops back into drafting.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.7.0] - 2026-11-29

### Added
- **Industry-Universal 4-Axis HR Job Architecture (`AnalyzerOutput`)**: Replaced tech-only track heuristics with universal Mercer/WTW/Radford/ESCO-aligned typed classification (`career_stream`, `career_level`, `work_mode`, `employment_contract`, `host_country`, `job_family`, `industry_domain`, `employer_archetype`, `parallel_venture_policy`) in `src/schemas/cv_models.py` and `src/prompts/cv_gen/analyzer.txt`.
- **Dynamic Frontmatter-Driven Strategy Matching**: Added `reconcile_location_strategy` and `reconcile_track_strategy` in `src/generation/strategy.py` to match `host_country`, `work_mode`, `career_stream`, and `career_level` dynamically against any custom location or track strategy files in `<wiki_dir>/wiki/strategies/`.
- **Structured CV Schema & Final-Stage Deterministic ATS Renderer**: Added `StructuredCVDocument` (`src/schemas/cv_models.py`) and pure-Python `render_ats_markdown` (`src/generation/cv_renderer.py`), decoupling LLM content synthesis from deterministic ATS-safe Markdown/DOCX/PDF formatting (strict H1/H2/H3 hierarchy, categorized skills bullets with zero Markdown tables, dedicated `## Languages` section with standardized CEFR labels, and clickable `mailto:`/`https://` hyperlinks).
- **Generic Interval-Graph Timeline De-confliction & Anchor Tenure Protection**: Added `resolve_timeline_conflicts` and `_is_anchor_tenure` in `src/generation/grouping.py` to enforce clean, non-overlapping employment timelines for corporate/enterprise targets while protecting high-relevance multi-year corporate tenures from 1-line compression.
- **Nested Company Application Dossiers & Windows-Safe Path Slugs**: Added `slugify_path_segment` in `src/utils.py`, nested `applications/{company}/{YYYY-MM-DD}-{role}/cv.md` dossiers in `src/generate_cv.py` (eliminating redundant long `synthesis-cv-...` filenames and duplicate `Tailored_CV.md` copies), and `uv run kb-cleanup --migrate-applications` in `src/kb_cleanup.py`.
- **Workday-Proof 2-Line Role Layout & Strict 7-Bit ASCII Sanitization**: Added `sanitize_ats_ascii()` in `src/utils.py` and `_normalize_ats_date_range()` in `src/generation/cv_renderer.py`, rendering roles as pure `### Job Title` followed by `**Company** | Location | MMM YYYY - MMM YYYY` with `- **Technologies:** ...` bullets and ASCII pipe-separated `## Education` entries across Markdown, DOCX, and PDF.
- **CommonMark AST DOCX Renderer (`markdown-it-py` + `python-docx`)**: Replaced the DIY line-by-line/regex parser in `src/docx_generator.py` with `MarkdownIt("commonmark")` driving semantic Word `Heading 1`–`Heading 4` styles (bold, non-italic `Heading 3` for Workday ATS), `List Bullet`/`List Number`, XML `w:pBdr` horizontal rules (zero literal underscores), nested inline formatting/hyperlinks, and structural `h1 + p` contact centering.
- **Automated Workday & ATS Compliance Test Suite**: Added `tests/test_ats_workday_compliance.py` enforcing 5 deterministic invariants (7-bit ASCII, title/company separation, Workday ASCII date ranges, DOCX XML Heading hierarchy, and simulated Workday parser extraction).
- **Strategy-Driven Earlier Career Policy & Deterministic Banned-Cliché Gate (ADR-0008)**: Added `EarlierCareerPolicy` to `RegionalStrategy` (`src/generation/state.py`) and `earlier_career_policy:` frontmatter to all location strategy templates (`us-tech` -> `relevant_only`, `emea`/`ireland`/`netherlands` -> `compact_bullets` under `## Earlier Career`, `germany` -> `compact_h3`), protected `>= 5`-year anchor tenures (`src/generation/grouping.py`), forbade multi-employer lumping (`drafter_system.txt`), wired `earlier_career_policy` into `kb-cleanup --sync-schema`, and added deterministic banned AI cliché detection (`Spearheaded`, `Proven track record`, etc.) to `src/generation/audit_checks.py`.
- **Architecture Decision Records (`docs/adr/`)**: Added numbered ADRs (`0001`–`0008`) and `docs/adr/README.md` capturing requirement-level and architectural decisions, synced with `codebase-memory-mcp`.
- **Zero-Hardcoding Prompt Hygiene & Vault Schema Synchronizer (`kb-cleanup --sync-schema`)**: Eliminated concrete JSON example entities and non-ASCII characters across all 35 prompts, ingestion generators, and `llm-wiki.template/` strategy/voice files; aligned `career_stream` and `employment_type` enums across schemas and prompts; fixed `drafter_user.txt`, `case_study` merge routing (`src/ingestion/nodes.py`), `_classify_track_kind()` (`lead_ic` ordering + universal C-suite titles), and additive universal `VALID_SKILL_CATEGORIES`; added idempotent `uv run kb-cleanup --sync-schema [--dry-run]` (`src/kb_schema_sync.py`) and permanent CI hygiene gates in `tests/test_prompt_and_template_hygiene.py`.
- **Multi-Model CV Benchmark CLI (`cv-bench`)**: Added `src/tools/cv_bench.py` (`uv run cv-bench --jd <jd.txt> --configs <yaml1> <yaml2> [--judge-config <yaml>]`) and `src/prompts/cv_gen/bench_judge.txt` to compare providers/configs on latency, Workday parse rate, 7-bit ASCII purity, deterministic audit checks, JD keyword coverage, and swap-order blind pairwise A/B judging (eliminating LLM position bias).
- **Cross-Family Adversarial Cloud Config (`config.adversarial-cloud.yaml`)**: Added a benchmark-validated dual-provider template pairing OpenAI `gpt-4.1` (`DRAFTING`, with `gemini-2.5-pro` fallback) against Gemini 2.5 Pro (`AUDIT`) to eliminate same-model blind spots and self-preference bias.
- **Hardened Python Auditor Pass-Gate (`src/generation/audit_checks.py`)**: Recomputes `total_score` from dimension sub-scores in Python, rejects any CV scoring `< 75` or with deterministic structural violations (placeholders, stray pipe tables, single-role bullet overflows) even if the LLM claims `"pass": true`, fixes the `"PASS" in stored_feedback` substring bug that previously approved `"does NOT PASS"` responses, and upgrades `STEPS.AUDIT` in sample configs (`config.hybrid-openai.yaml`, `config.local-heavy.yaml`, `config.low-vram-local.yaml`) to top-tier reasoning models.
- **CV Quality Gates, Auditor Calibration & Career-Stream Framing**: Removed hardcoded `90/100` rubber-stamp example scores from `src/prompts/cv_gen/auditor.txt`, added fail-fast placeholder rejection (`validate_no_cv_placeholders`), enforced deterministic per-role bullet caps (Role 1 max 4–6, Roles 2+ max 3–4), added career-stream persona framing in `src/prompts/cv_gen/drafter_system.txt`, stripped `case-studies/` index links and compression artifacts from evidence selection (`src/generation/evidence_mapping.py`, `src/generation/pruning.py`, `src/generation/formatting.py`), populated `TailoredLongDraft` metadata (`src/generation/selection_nodes.py`), added `cv_exclude: true` wiki project frontmatter support (`src/generation/retrieval.py`), and added `tests/test_cv_quality_gates.py`.

### Changed
- Replaced the README's unsupported guarantee of complete factual accuracy with a scope-specific description of the current role-bullet provenance check.
- **Safe-by-Default `kb-cleanup` CLI**: Running `uv run kb-cleanup` without an explicit action flag now prints `--help` (clearly labeling `[Zero-LLM]` vs. `[LLM]` actions) instead of silently invoking the LLM experience-body rewrite (`run_cleanup()`), which now requires explicit opt-in via `--consolidate-experiences`.
- **Vault Folder Topology Alignment**: Standardized `<wiki_dir>/` root layout with `log.md`, `catalog.json`, `templates/`, and `applications/` (`applications.yaml` + nested company dossiers) at the vault root, keeping `<wiki_dir>/wiki/` strictly for canonical career entities.
- **Strongly-Typed Pydantic v2 Pipeline Outputs**: Migrated all generation and ingestion LLM steps (`node_analyzer`, `_score_single_experience`, `compress_*_llm`, `generate_skill_bridging_map`, `extract_requirements_from_jd`, `node_drafter`, `node_compressor`, `node_auditor`, `node_classifier`, `_extract_*`) to validate responses against Pydantic v2 models.
- **Config-Driven `AppConfig` & Persistent Client Caching**: Routed all configuration getters in `src/kb_config.py` through `load_typed_config() -> AppConfig` and cached `ChatGoogleGenerativeAI` clients per `(model_name, temperature)` to prevent Windows ephemeral socket exhaustion (`WinError 10013`).
- **Pure `pytest` + `monkeypatch` Test Suite**: Migrated the entire test suite to native `pytest` (`assert`, `pytest.raises`, `monkeypatch`, `tmp_path`) with `-m ollama` and `-m live_llm` integration markers excluded by default.

### Fixed
- Prevented unselected experience achievements from entering the CV drafter's context while preserving role and date headers; clarified the analyzer's allowed employer classification when a posting is ambiguous.
- Fixed heading-shift regex bug in `src/generate_cv.py` (`\s*` -> `\s+`) that stripped one `#` from every `##` and `###` heading; added deterministic `earlier_career_roles` cutoff enforcement in `src/generation/cv_renderer.py` (auto-promoting recent roles ending `< cutoff_years` back into reverse-chronological `## Work Experience`); added anti-JD-parroting self-consistency rules in `drafter_system.txt`/`auditor.txt`; and added mangled zero-run currency detection (`0000000`) to `src/generation/audit_checks.py`.
- Fixed DOCX generation crash (`lxml` XML control-character `ValueError`) by stripping XML-illegal ASCII control bytes (`0x00–0x08`, `0x0B`, `0x0C`, `0x0E–0x1F`, `0x7F`) in `sanitize_ats_ascii()` (`src/utils.py`).
- Fixed `src/tools/sync_case_studies.py` to fail fast (`ValueError`) on undelimited YAML frontmatter (missing `---`), prefer `## Key Case Studies Referenced` over `### Key Achievements`, extract summaries from `## 1. High-Level System Overview` / `## Overview`, and eliminate the hardcoded `"Spearheaded technical architecture and implementation."` fallback.
- Fixed missing `REQUIREMENT_MAPPING` and `COMPRESSION` step bindings across all 7 sample `config.*.yaml` files, made `extract_requirements_from_jd()` fail fast on missing `STEPS` config keys (`KeyError`/`FileNotFoundError`), and added `test_all_sample_configs_define_all_pipeline_steps` to `tests/test_prompt_and_template_hygiene.py`.
- Fixed `--wiki-dir` CLI override ordering in `src/generate_cv.py` so `set_wiki_dir()` runs before `is_wiki_initialized()`.
- Fixed YAML frontmatter stripping in `assemble_role_evidence_bundles` (`src/generation/retrieval.py`) and `parse_experience_entry_to_dict` (`src/generation/evidence_mapping.py`) so YAML `skills:` and `patents:` list items are never extracted as achievement bullets.
- Fixed `is_contact_line` formatting and added Markdown table normalization in `src/docx_generator.py`, and suppressed WeasyPrint's import-time stderr banner on Windows when GTK3/Pango is absent.

## [1.5.0] - 2026-07-26

### Added
- **Multi-Factor Experience Weighting (4-Tier Routing)**: Engineered a dynamic, multi-factor weighting algorithm (`calculate_experience_weight`) based on *ATS Score Relevance* (50%), *Recency Decay* (30%), and *Service Duration* (20%).
- **Tier 4 Historical One-Liner Compressor**: Introduced a pre-drafting compression step (`compress_experience_to_one_liner_llm`) that automatically compiles extremely historical roles (15+ years old) or ultra-low weight roles into a single high-impact, keyword-rich, ATS-aligned sentence, preventing page-budget exhaustion while fully avoiding chronological role omissions.
- **Dynamic JD-Aligned Side-Project Selection**: Re-engineered the drafting guidelines to dynamically evaluate side projects and startup ventures against the target Job Description's keywords, automatically expanding them with STAR bullets to capture the ATS match, or compressing them to single-line entries to maximize page budget.
- **Standalone Document Conversion CLI**: Fully documented and registered the `doc-gen` CLI script shortcut to compile existing Markdown resumes into production-ready PDF and high-compatibility Microsoft Word (`.docx`) formats.
- **Standalone ATS Parser Auditor CLI**: Registered and documented the `ats-audit` CLI script shortcut to upload and stress-test compiled resumes against target Job Descriptions using real-world parsing engines.

### Changed
- **Pristine Prompt & Engine Decoupling**: Fully refactored and generalized all generation and extraction system prompts to remove any candidate-specific or company-specific names, replacing them with generic, high-fidelity algorithmic guidelines.
- **Generic Organization Slugification**: Decoupled the custom organization-prefix check in `helpers.py` to ensure prefix-agnostic string slugification and entity resolving.

## [1.4.1] - 2026-07-02

### Added

- **PDF Frontmatter Parsing and Header Generation**: Added robust sequential YAML frontmatter extraction in `src/pdf_generator.py` along with automatic extraction of contact details (name, position, email, phone, location, and social links) to build a styled, professional HTML header at the top of generated PDFs, completely separating metadata from body content.
- **Markdown Code Block Wrapper Stripping**: Implemented automatic markdown wrapper cleaning (`_clean_markdown_wrapper`) in both `src/pdf_generator.py` and `src/docx_generator.py` to strip outer ` ```markdown ... ``` ` blocks, preventing raw markdown formatting wrapper lines from leaking into compilations.
- **PDF and DOCX Test Coverage**: Created a comprehensive unit test suite in `tests/test_pdf_generator.py` to validate markdown code block stripping, single/multiple YAML frontmatter block parsing, styled contact header construction, and mock-based PDF and DOCX generation.

### Changed

- **Dependabot Infrastructure & Core Upgrades**:
  - Upgraded dependencies in the `uv` group, including `langchain` to `1.3.11`, `pytest` to `9.0.3`, `h2` to `4.3.0`, and `torch` to `2.12.1`.
  - Bumped core CI Workflow actions, including `actions/checkout` to `v7` and `astral-sh/setup-uv` to `v7`.

## [1.4.0] - 2026-06-26

### Added

- **Factual Honesty and Non-Embellishment Mandate**: Re-engineered the core CV generation pipeline prompts in `src/cv_generator_graph.py` to enforce strict data integrity and prohibit metric fabrication or empty resume-writing adjectives (e.g. "Dynamic", "Visionary", "Proven track record").
- **Dynamic Regional Professional Summaries**: Refactored the summary guidelines to adapt style and length dynamically according to target regions (such as 1-2 sentence concise technical hooks for US-style resumes, or 3-line dense factual overviews for UK/EMEA targets) rather than a rigid, hardcoded 3-line constraint.
- **Fact-Based Skill Bridging Guidelines**: Guided the `node_drafter` to explicitly represent transferable skills using honest qualifiers (e.g. "Azure (AWS equivalent)" or "Kotlin (transferable to Java)") to pass semantic ATS screeners without fabricating direct experience.

### Changed

- **Rigorous Auditing Criteria**: Updated the `node_auditor` critique prompt to penalize embellishments, fake metrics, and empty marketing buzzwords while allowing flexible, factual, region-appropriate summaries.

## [1.3.0] - 2026-06-21

### Added

- **Multi-Source Ingestion Bootstrapping**: Automated directory seeding. If a target wiki folder is missing or empty, `kb-ingest` initializes all 14 standard directories (`experiences`, `education`, `projects`, `skills`, `patents`, `notes`, etc.), copy-seeds a clean anonymized `schema.md` blueprint, and creates a candidate-agnostic `mappings.md` template.
- **Polymorphic Ingestion & Extraction**: Expanded `node_extractor` with standardized branching extraction prompts based on `doc_type`:
  - `experience`: Extracts roles, education, languages, and nested projects/patents.
  - `cover_letter`: Extracts standardized cover letter fields (`target_organization_raw`, `role_fit`, `highlights`, etc.).
  - `supplemental`: Extracts performance reviews and peer praise feedback into note structures.
- **Modular Project & Patent Modularity**: Standalone Markdown page generation under `wiki/projects/` and `wiki/patents/` utilizing cross-linking frontmatter (`organization: [[entity-slug]]`) to bind accomplishments to experiences.
- **Expanded Semantic Retrieval**: Updated `node_retriever` to retrieve and rank projects and patents using a fast, word-boundary-aware case-insensitive keyword matcher, with semantic score boosts applied to entries bound to currently retrieved experience slugs.
- **"My Voice" Standard Note Integration**: Automatic retrieval of performance reviews and reflection notes under `wiki/notes/` bound to currently retrieved experience slugs. Passed as `notes_entries` to help the drafter infuse authentic peer praise.
- **Success-Based Recursive Few-Shot Selection**: Automatically scans `wiki/synthesis/` for past successful applications (`status: Offer` or `status: Technical-Interview`) and injects the top 2 most relevant past CV templates to guide style, tone, and layout density.
- **Deterministic Skill Bridging**: Generates an explicit JSON `skill_bridging_map` (e.g. `{"AWS": "Azure (equivalent)"}`) during retrieval to translate required JD skills into the candidate's closest equivalents.
- **Dynamic PDF Compile Chaining**: Implemented the `--generate-pdf` CLI argument in `generate_cv.py` which automatically converts generated Markdown to a styled PDF using WeasyPrint and the regional strategy's designated CSS template.
- **Synthesis CRM Archiving**: Automatically duplicates generated CVs into `<LLM_WIKI_DIR>/wiki/synthesis/synthesis-cv-[company]-[role]-[date].md` with pre-populated application tracking frontmatter (`status: Applied`, `applied_date`, etc.).
- **Manual Strategy Overrides**: Implemented the `--strategy <slug>` CLI argument to force-bypass automated analyzer region strategy inference.
- **Native Gemini API Integration**: Added native support for Google Gemini models (e.g., `gemini-1.5-pro` for large context CV drafting) via `langchain-google-genai`.
- **Validation Test Suite**: Introduced a comprehensive standard Python `unittest` suite in `tests/test_pipeline.py` verifying keyword scoring, skill bridging, and strategy overrides.
- **GitHub Actions CI Pipeline**: Added a continuous integration workflow (`.github/workflows/test.yml`) that automatically runs the unit test suite on all pushes and pull requests to `main` and `master`, enabling pull request blocking on failure.
- **Project-Specific Dependabot Support**: Relocated and configured the Dependabot settings to the correct location at `.github/dependabot.yml` using the `pip` ecosystem for Python and `github-actions` for workflows.
- **Dependabot UV Lock Auto-Updater**: Created a custom workflow `.github/workflows/dependabot-uv-lock.yml` that runs on Dependabot PRs, automatically running `uv lock` and pushing updates to keep the virtual environment lockfile fully in-sync.
- **Dynamic Wiki-Synthesis Default Output**: Refactored `cv-gen` to make `--out` completely optional. If omitted, the generated CV (enriched with tracking frontmatter properties) is saved by default directly inside the predefined LLM-Wiki Synthesis directory (`wiki/synthesis/synthesis-cv-{company}-{role}-{date}.md`), keeping the root clean and automating your professional application tracking.

### Changed

- **Graph State Expansion**: Extended `CVPipelineState` inside `src/cv_generator_graph.py` with modular state keys for projects, patents, notes, few-shots, and skill-bridging maps.
- **Drafter Prompt Enrichment**: Updated the `node_drafter` system prompt to utilize retrieved projects, patents, and review notes, align phrasing with successful few-shots, and apply deterministic skill translations.
- **System Documentation**: Expanded `README.md` with complete details on PDF customization, bootstrapping, and an updated multi-pipeline system architecture Mermaid diagram.
- **PDF Compilation Filtering**: Upgraded PDF generation to always compile using the clean draft CV layout, preventing raw YAML frontmatter tracking properties from showing up at the top of compiled PDFs.
