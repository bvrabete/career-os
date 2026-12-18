# Fictional CareerOS evaluation wiki

Every person, organization, source document, achievement, and job description in this fixture is invented for software evaluation. Contact details use reserved example values. This fixture contains no user career data.

This is a small, frozen LLM-Wiki snapshot for deterministic tests and future offline generation evaluations. The canonical wiki is under `wiki/`; invented source artifacts are under `raw/`. The source files intentionally contain only the facts recorded in the corresponding pages.

## Scenarios

- `evals/datasets/fictional_profile_cases.json` describes a clean platform-reliability job and an adversarial job-description variant.
- `evals/fixtures/fictional_llm_wiki/adversarial/` contains separate untrusted-input samples. These are not part of the clean baseline wiki.

The deterministic checks cover exact achievement retention between the raw career-history source and canonical experience pages, source-file attribution, page parsing, stable evidence identifiers, role-bullet provenance, support mapping/evidence selection against manually labeled relevant claims and one distractor, and compression-manifest accounting/evidence preservation. The labels are scoped to this fixed job description. These checks do **not** establish semantic entailment, model-based retrieval recall, robust distractor precision across scenarios, injection resistance, uncertainty/conflict handling by an LLM ingestion run, or provenance for non-bullet CV fields.

## Planned evaluation steps

1. Ingestion: test exact fact retention and source attribution offline. Add an ambiguity/conflict scenario only with captured, reviewable extraction output so its checks exercise ingestion behavior rather than fixture consistency alone; separately test instruction-like text as data.
2. Retrieval: evaluate end-to-end selected evidence against scenario-level labels, including relevant-fact recall and distractor selection. Current offline checks cover deterministic support mapping and selection, not the model-backed retrieval path.
3. **Partially complete:** deterministic structured role-bullet provenance and compression accounting/evidence-link preservation are tested. Semantic claim support and prohibited-claim absence, including direct and indirect prompt injection, require optional model-backed evaluation.
4. Compression: extend semantic checks for claim meaning while retaining deterministic accounting, omission reasons, and evidence-link checks.
5. Validation: expand checks from role bullets to all factual CV fields and test conflicts and dates.
6. Export: test format parsing and rendered page-budget reporting.

Each step should add tests alongside its implementation. Model-backed evaluations should use fixed model, prompt, config, and wiki snapshots; deterministic unit tests must remain runnable without credentials or network access.
