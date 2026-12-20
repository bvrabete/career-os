# ADR-0005: Strict 7-Bit ASCII Sanitization, Workday-Proof Role Layout & CommonMark AST DOCX Renderer

- **Status:** Accepted
- **Date:** 2026-11-29

## Context
Real-world Workday ATS imports revealed two systemic failures in generated CVs:
1. **UTF-8 Mojibake & Date-Range Failures:** Multi-byte typographic characters (`—`, `–`, `€`, `£`, curly quotes, `\u00a0`, and extended diacritics like `Timișoara`) were mangled into `â€”`, `â€“`, `â‚¬`, and `?` by legacy ATS Windows-1252 decoders, breaking Workday's date-range regexes (which expect plain ASCII `-`).
2. **Dropped Company Names & Scrambled Dates:**
   - `cv_renderer.py` emitted `### Job Title — Company` on a single line; when titles contained commas, Workday parsed the whole line as `Job Title` and left `Company` empty.
   - `docx_generator.py` used a DIY line-by-line/regex parser that rendered `#`, `###`, and `####` as `Normal` paragraphs (with `###` styled bold + italic, visually colliding with `*Technologies: ...*`), broke soft-wrapped multi-line paragraphs, rendered `---` as 70 literal `_` characters, ignored ordered lists and inline code, and failed on nested inline Markdown like `**[link](url)**`.
   - `pdf_generator.py` did not call `normalize_markdown_tables()`, creating PDF/DOCX parity drift.

## Decision
1. **Strict 7-Bit ASCII Default (`sanitize_ats_ascii` in `src/utils.py`):** Normalize all rendered CV Markdown, DOCX, and PDF text to 7-bit ASCII (`ord(c) < 128`): `—`/`–`/`−` -> `-`, curly quotes -> `'`/`"`, `€` -> `EUR `, `£` -> `GBP `, `\u00a0` -> ` `, and `NFKD` diacritic stripping (`Timișoara` -> `Timisoara`).
2. **Workday-Proof 2-Line Role Layout (`src/generation/cv_renderer.py`):**
   - Line 1 (`###`): Pure Job Title only (`### Senior Software Engineering Manager, AI & Platform Transformation`).
   - Line 2: `**Company** | Location | MMM YYYY - MMM YYYY` (with optional `| Contract` / `| Co-Founder` for non-permanent roles) using ASCII date ranges (`_normalize_ats_date_range`).
   - Technologies rendered as a bullet (`- **Technologies:** ...`) so it stays bound to the role list.
   - Education rendered with ASCII pipe separators (`- **Degree** | Institution, Location | Year`).
3. **CommonMark AST DOCX Renderer (`markdown-it-py` + `python-docx` in `src/docx_generator.py`):**
   - Reject Pandoc (`pypandoc`) as overkill (adds a ~50–80 MB native binary and static binary `.docx` theme templates).
   - Replace the DIY line-by-line/regex parser with pure-Python `markdown-it-py` (`MarkdownIt("commonmark")`) driving `python-docx`.
   - Map `#` -> `Heading 1`, `##` -> `Heading 2`, `###` -> `Heading 3` (bold, **non-italic**), `####` -> `Heading 4`, bullet/ordered lists -> `List Bullet`/`List Number`, `hr` -> Word XML `w:pBdr` bottom border (zero literal underscores), and structural `h1 + p` contact centering.
4. **PDF/DOCX Parity (`src/pdf_generator.py`):** Apply both `normalize_markdown_tables()` and `sanitize_ats_ascii()` before `markdown2.markdown()`.
5. **Automated Compliance Gate (`tests/test_ats_workday_compliance.py`):** Enforce 5 deterministic invariants (7-bit ASCII, title/company separation, Workday date regex, DOCX XML Heading hierarchy, and simulated Workday parser extraction).

## Consequences
- 100% OS-independent pure-Python rendering with full Markdown -> DOCX -> PDF semantic parity.
- Eliminates mojibake, dropped company names, and shifted dates in Workday/Taleo/iCIMS imports.
- Automated regression protection via `tests/test_ats_workday_compliance.py`.
