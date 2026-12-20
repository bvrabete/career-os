# ADR-0002: Short Windows-Safe Nested Application Dossiers & Slugification

- **Status:** Accepted
- **Date:** 2026-11-28

## Context
Previously, `cv-gen` archived applications using flat folders and redundant filenames such as:
`applications/2026-11-25-company-long_role_title/synthesis-cv-company-long_role_title-2026-11-25.md`
alongside duplicate `Tailored_CV.md` exports. This caused three problems:
1. Paths frequently exceeded Windows' 260-character `MAX_PATH` limit, causing `FileNotFoundError` and unreadable files.
2. Incomplete space/punctuation normalization produced ugly `__`, `_-_`, and trailing `_` sequences.
3. Repeating company, role, and date in both folder and file names added noise with zero information value.

## Decision
1. Standardize path segment normalization in `slugify_path_segment()` (`src/utils.py`): lowercase, convert whitespace/underscores/punctuation to `-`, collapse repeated `-+` to a single `-`, trim leading/trailing `-`, and enforce a configurable max length (default 40 chars on word boundaries).
2. Store application dossiers in a short, nested company hierarchy:
   `<wiki_dir>/applications/{company}/{YYYY-MM-DD}-{role}/`
   containing concise canonical filenames: `cv.md`, `jd.md`, `cv.docx`, `cv.pdf`, `audit-scorecard.json`, and `long-matching-draft.json`.
3. Provide a safe, idempotent migration command (`uv run kb-cleanup --migrate-applications [--dry-run]`) to migrate legacy flat dossiers and `wiki/synthesis/` archives without data loss.

## Consequences
- Keeps Windows paths well under 260 characters even for deep vault directories.
- Groups multiple applications to the same company cleanly under one folder.
- Eliminates duplicate `Tailored_CV.md` copies inside dossiers.
