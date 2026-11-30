# ADR-0006: CV Quality Gates, Auditor Score Calibration & Career-Stream Framing

- **Status:** Accepted
- **Date:** 2026-11-30

## Context
An Executive HR & Recruiter audit of generated dossiers (`ClickHouse`, `NVIDIA`, `Acuity Brands`, `Siemens`) uncovered six systemic quality failures:
1. **Auditor Rubber-Stamping (`90/100` on every run):** `src/prompts/cv_gen/auditor.txt` hardcoded example scores (`45`, `27`, `18`, `90`, `"pass": true`) in its JSON schema example, causing the Auditor LLM to echo `90/100` even on broken CVs.
2. **Placeholder & Chatbot Leakage:** `parse_and_render_structured_cv` silently fell back to raw Markdown when JSON validation failed, letting template placeholders (`# [Your Full Name]`, `your.email@example.com`, `University of [Your University]`, `Feel free to customize...`) pass through.
3. **Single-Role Bullet Dumps (14-15 bullets):** `pruning.py` passed all achievements for 3-page targets and `drafter_system.txt` lacked per-role bullet caps, allowing the most recent role to consume 60% of the CV while starving or dropping other recent roles (creating unexplained employment gaps).
4. **Career-Stream Blindness:** `drafter_system.txt` framed every candidate as an `"Executive"` managing headcount/budgets even on hands-on `individual_contributor` roles.
5. **Corrupted Evidence Selection:** `parse_experience_entry_to_dict` extracted `[[case-studies/...]]` index links as achievement bullets, `_build_tailored_long_draft` hardcoded `organization=""`, and `_extract_compressed_summary` leaked raw JSON list wrappers and broken `**:` bold prefixes.
6. **No Opt-Out for Meta-Projects:** Wiki project files had no frontmatter mechanism to exclude sensitive/meta projects from job application CVs.

## Decision
1. **Calibrated Auditor Prompt (`src/prompts/cv_gen/auditor.txt`):** Remove all hardcoded example integers and `"pass": true`, replacing them with angle-bracket placeholders and explicit deduction rules for placeholders, career-stream mismatches, single-role bullet bloat, and unexplained recent gaps.
2. **Fail-Fast Placeholder Gate & Deterministic Bullet Caps (`src/generation/cv_renderer.py`, `src/generation/nodes.py`, `src/prompts/cv_gen/drafter_system.txt`):**
   - Raise `ValueError` immediately if any placeholder or chatbot phrase appears in rendered output (`validate_no_cv_placeholders`).
   - Enforce per-role bullet caps both in prompt instructions and deterministically via `compress_structured_cv_deterministically(cv, max_pages)`: Role 1 max `4`/`5`/`6` bullets (1/2/3 pages), Roles 2+ max `3`/`4`/`4`, earlier roles `1`/`1`/`2`.
3. **Career-Stream Framing (`src/prompts/cv_gen/drafter_system.txt`):** Explicitly tailor summary, scope, and bullet selection to `individual_contributor`, `people_management`, `executive_leadership`, or `advisory_governance`.
4. **Clean Evidence Extraction (`src/generation/pruning.py`, `src/generation/evidence_mapping.py`, `src/generation/selection_nodes.py`, `src/generation/formatting.py`):** Strip `case-studies/` index links from bullet extraction, cap candidate achievements per role (`8` for 3-page, `6` for 2-page, `4` for 1-page), populate `organization`/`location`/`dates_display` in `TailoredLongDraft`, and sanitize JSON-list / `**:` compression artifacts.
5. **Generic Project Exclusion (`src/generation/retrieval.py`):** Skip any wiki project file with `cv_exclude: true` in its YAML frontmatter (keeping `src/` 100% candidate-agnostic).
6. **Automated Regression Gate (`tests/test_cv_quality_gates.py`):** Enforce all 6 invariants in CI.

## Consequences
- Eliminates rubber-stamped `90/100` audits and placeholder leaks.
- Produces balanced, career-stream-accurate CVs across IC, Management, and Executive roles without hardcoding candidate-specific rules.
