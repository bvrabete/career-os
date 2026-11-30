# ADR-0007: Zero-Hardcoding Prompt Hygiene, Canonical Enum Parity & Vault Schema Synchronization

- **Status:** Accepted
- **Date:** 2026-11-30

## Context
A full 5-bucket audit across all 35 prompt files (`src/prompts/`), 53 Python modules (`src/`), and `llm-wiki.template/` (`conductor/prompt-and-code-hardcoding-audit.md`) uncovered recurring drift and hardcoding patterns:
1. **Enum & Prompt-Code Contract Drift:** `AnalyzerOutput` emitted `professional_ic`/`executive`/`operations_support`, while `drafter_system.txt` and `auditor.txt` checked `individual_contributor`/`executive_leadership`/`advisory_governance`; `employment_type` drifted between `"Startup / Co-Founder"` and `"Co-Founder"`; `drafter_user.txt` ended by asking for `"Markdown CV"` instead of `StructuredCVDocument JSON`; `src/ingestion/nodes.py` routed `case_study` merges to `merge_language.txt`.
2. **Echo-Prone JSON Examples & Non-ASCII Leakage:** Concrete locations (`"Netherlands"`), fake names (`"Jane Doe"`), and Unicode dashes/arrows (`—`, `–`, `→`) existed across 14 prompts, 5 ingestion generators, and 6 `llm-wiki.template/` files (including `ireland.md` instructing an en-dash `–`).
3. **Profession/Tech-Only Bias:** `VALID_SKILL_CATEGORIES` restricted skills to tech categories; `_classify_track_kind()` returned `"ic"` before checking `lead_ic` and omitted non-tech C-suite titles (`cfo`, `coo`, `cmo`, `ciso`); `education.py` defaulted missing language proficiency to `"Native"`.
4. **Existing Vault Synchronization Gap:** Upgrading `llm-wiki.template/` only benefited newly initialized vaults, leaving existing user vaults with legacy `region:` / `type: strategy` frontmatter, missing `career_stream:`/`aliases:`, and Unicode dashes.

## Decision
1. **Canonical Enum & Contract Alignment:** Synchronize `career_stream` (`professional_ic`, `people_management`, `executive`, `operations_support`) and `employment_type` (`VALID_EMPLOYMENT_TYPES`) across schemas and prompts; fix `drafter_user.txt`, `src/ingestion/nodes.py` (`case_study` -> `merge_project.txt`), `_classify_track_kind()` (`lead_ic` ordering + universal C-suite regexes), and `education.py` proficiency default.
2. **Pure 7-Bit ASCII & Zero Concrete Examples:** Normalize all 35 prompts, ingestion generators, and `llm-wiki.template/` strategy/voice files to 7-bit ASCII and replace concrete JSON example entities with typed angle-bracket descriptors (`<string: ...>`, `<enum1 | enum2>`).
3. **Additive Industry-Universal Skill Categories:** Expand `VALID_SKILL_CATEGORIES` in `src/schemas/wiki_models.py` additively with universal categories (`Domain-Expertise`, `Methodology`, `Certification`, `Tool-System`, `Governance-Compliance`, `Operations`, `Finance`, `Clinical`, `Legal`, `General`) for 100% backwards compatibility.
4. **Idempotent Vault Schema Synchronizer (`uv run kb-cleanup --sync-schema [--dry-run]`):** Add `src/kb_schema_sync.py` to upgrade `schema.md`, migrate legacy `region:` -> `regions:`, merge canonical `aliases`/`is_fallback`/`career_stream`/`career_levels` frontmatter keys, and normalize Unicode arrows/dashes to ASCII while preserving all custom user prose and custom strategy files.
5. **Permanent CI Hygiene Gates & `AGENTS.md` Mandate:** Enforce pure ASCII, zero concrete JSON score/pass literals, enum parity, and strategy frontmatter parity in `tests/test_prompt_and_template_hygiene.py`, and codify the **Prompt Engineering & Zero-Hardcoding Mandate** in `AGENTS.md` and `.agents/AGENTS.md`.

## Consequences
- Prevents regressions via automated CI checks rather than manual whack-a-mole.
- Allows existing `llm-wiki` vaults to upgrade non-destructively via `uv run kb-cleanup --sync-schema --dry-run` / `--sync-schema`.
