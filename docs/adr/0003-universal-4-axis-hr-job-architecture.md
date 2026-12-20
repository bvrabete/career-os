# ADR-0003: Industry-Universal 4-Axis HR Job Architecture & Dynamic Strategy Matching

- **Status:** Accepted
- **Date:** 2026-11-29

## Context
The initial JD analyzer relied on a rigid, software-engineering-only 5-track rubric (`executive`, `ic`, `architect`, etc.) and loose string matching for country/region. This failed in two critical ways:
1. Individual Contributor (IC) roles with senior wording were misclassified as `executive`.
2. Non-tech professions (finance, healthcare, operations, legal, marketing) could not be classified accurately because the rubric assumed tech-specific job titles.

## Decision
1. Replace the 5-track tech rubric with an industry-universal **4-Axis HR Job Architecture** aligned with Mercer IPE / WTW / Radford / ESCO standards in `AnalyzerOutput` (`src/schemas/cv_models.py`) and `src/prompts/cv_gen/analyzer.txt`:
   - `career_stream`: `individual_contributor`, `people_management`, `executive_leadership`, `advisory_governance`
   - `career_level`: `entry`, `mid`, `senior`, `lead_principal`, `manager`, `director`, `vp`, `c_suite`
   - `work_mode`: `onsite`, `hybrid`, `remote_country`, `remote_regional`, `remote_global`
   - `employment_contract`: `permanent`, `fixed_term`, `contract_freelance`, `fractional_advisory`, `internship`
   - Plus `host_country`, `job_family`, `industry_domain`, `employer_archetype`, and `parallel_venture_policy`.
2. Match location and track strategies dynamically against YAML frontmatter (`country_codes`, `work_modes`, `career_streams`, `career_levels`) in `<wiki_dir>/wiki/strategies/` via `reconcile_location_strategy` and `reconcile_track_strategy` (`src/generation/strategy.py`).

## Consequences
- Works uniformly across any profession or industry without hardcoded tech job titles.
- Prevents IC roles from ever receiving executive-track formatting or vice versa.
- Allows users to add custom regional or career-track strategy Markdown files in their vault without modifying Python code.
