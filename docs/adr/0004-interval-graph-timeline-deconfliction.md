# ADR-0004: Generic Interval-Graph Timeline De-confliction & Anchor Tenure Protection

- **Status:** Accepted
- **Date:** 2026-11-28

## Context
Candidates with concurrent side ventures, advisory roles, or short overlapping contracts often triggered red flags during corporate/enterprise recruiter reviews ("moonlighting" perception) or caused short, keyword-dense contracts to outrank multi-year institutional leadership tenures and compress anchor roles into 1-liners.

## Decision
1. Implement generic interval-graph overlap resolution (`resolve_timeline_conflicts`) in `src/generation/grouping.py`, wired into `src/generation/pruning.py`, governed by the JD's `parallel_venture_policy` (`strict_single_timeline` vs. `allow_parallel_ventures`).
2. Under `strict_single_timeline`:
   - Demote concurrent side ventures that overlap recent permanent roles.
   - Clamp gap-bridging ventures to their non-overlapping date window.
   - Suppress subsumed low-relevance short contracts.
3. Protect multi-year high-relevance corporate tenures via `_is_anchor_tenure` so they are never compressed into 1-line summaries.
4. Keep all tenure/relevance thresholds configurable via `AppConfig` (`src/schemas/config_models.py`).

## Consequences
- Produces clean, non-overlapping corporate timelines when applying to enterprise employers while retaining full founder/advisory visibility for startup/fractional roles.
- Preserves anchor leadership roles in full STAR detail.
