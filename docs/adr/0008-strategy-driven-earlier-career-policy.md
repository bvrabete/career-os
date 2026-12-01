# ADR-0008: Strategy-Driven Earlier Career Policy & Deterministic Banned-Cliche Audit Gate

- **Status:** Accepted
- **Date:** 2026-12-01

## Context
Cross-model benchmarks (`config.gemini` vs. `config.openai` vs. `config.adversarial-cloud`) revealed two remaining structural/editorial gaps:
1. **Rigid Earlier-Career Rendering:** Models either emitted 11–12 separate `###` role headers going back to 1995 (diluting executive scannability on 2-page EMEA/NL CVs) or lumped multiple unrelated employers into a single `###` entry (`Intel, Allwayswithyou, DALSA, BlackBox & others`), breaking Workday company extraction and burying flagship 10-year tenures.
2. **Banned AI Cliches Slipping Past LLM Auditors:** Both Gemini and OpenAI drafts occasionally emitted `"Spearheaded"` and `"Proven track record"` despite prompt bans.

## Decision
1. **Strategy-Driven `earlier_career_policy` (`src/generation/state.py`, `llm-wiki.template/wiki/strategies/locations/*.md`, `src/kb_schema_sync.py`):**
   - Store `earlier_career_policy` in each location strategy's YAML frontmatter (`cutoff_years_since_end: 15`, `anchor_tenure_min_years: 5`, `relevance_promotion_threshold: 75`, `render_mode`, `include_technologies_line: false`).
   - Regional defaults: `us-tech.md` -> `"relevant_only"`; `emea.md` / `ireland.md` / `netherlands.md` -> `"compact_bullets"` (1 line per role under `## Earlier Career`); `germany.md` -> `"compact_h3"` (Workday-parseable `###` + 1 bullet, no `- **Technologies:**` line).
   - Sync automatically to existing user vaults via `uv run kb-cleanup --sync-schema`.
2. **End-Date Cutoff & Anchor Tenure Protection (`src/generation/grouping.py`, `src/prompts/cv_gen/drafter_system.txt`):**
   - Measure earlier-career cutoff strictly by `end_date` (`>= 15` years since role ended).
   - Protect any flagship tenure lasting `>= 5` years within the cutoff window as an Anchor Tenure (never demoted or lumped).
   - Explicitly forbid merging multiple distinct employers into one `organization` string.
3. **Deterministic Banned-Cliche Audit Gate (`src/generation/audit_checks.py`):**
   - Flag `"Spearheaded"`, `"Proven track record"`, `"Orchestrated"`, `"Synergized"`, `"Visionary"`, and `"Paradigm"` deterministically in `run_deterministic_audit_checks()`.

## Consequences
- Every location strategy controls its own earlier-career density without global hardcoding.
- Flagship 5+ year tenures remain prominent and Workday-parseable while >15-year tails stay compact.
- Banned AI cliches are deterministically blocked before final export.
