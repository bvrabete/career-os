# ADR-0001: Strongly-Typed Pydantic v2 Pipeline & Deterministic Final-Stage ATS Renderer

- **Status:** Accepted
- **Date:** 2026-11-28

## Context
Earlier versions of `cv-gen` and `kb-ingest` passed raw LLM-generated Markdown strings between graph nodes. LLMs frequently introduced formatting drift (Markdown pipe tables in skills/languages sections, inconsistent heading levels, non-clickable bare URLs, slash-joined verbs like `Architected/deployed`, and YAML wrapper leakage) that degraded ATS parsing and required brittle regex post-processing.

## Decision
1. All intermediate LLM calls across `cv-gen` and `kb-ingest` must validate against strongly-typed Pydantic v2 schemas in `src/schemas/cv_models.py` (`AnalyzerOutput`, `ExperienceScoreOutput`, `CompressedSummaryOutput`, `SkillBridgingOutput`, `RequirementMapperOutput`, `StructuredCVDocument`, `AuditOutput`, `ClassifierOutput`, `ExperienceExtractionOutput`, `CoverLetterExtractionOutput`, `SupplementalExtractionOutput`, `CaseStudyExtractionOutput`).
2. Formatting is decoupled from LLM content synthesis: `node_drafter` and `node_compressor` produce structured `StructuredCVDocument` JSON, and a deterministic pure-Python renderer (`src/generation/cv_renderer.py`) produces the final ATS-safe Markdown.
3. Configuration is validated via `AppConfig` (`src/schemas/config_models.py`) with strict fail-fast semantics and zero silent fallbacks.

## Consequences
- Eliminates LLM formatting drift, stray Markdown pipe tables, and broken contact hyperlinks.
- Guarantees reproducible, unit-testable CV layout independent of LLM provider quirks.
- Requires keeping Pydantic schemas aligned with prompt templates in `src/prompts/`.
