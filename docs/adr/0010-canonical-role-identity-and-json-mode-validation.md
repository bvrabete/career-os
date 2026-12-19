# ADR-0010: Canonical Role Identity & JSON-Mode Structured Output Validation

- **Status:** Accepted
- **Date:** 2026-12-19
- **Decision owners:** CareerOS maintainers

## Context

The semantic regression traces showed the drafter returning a generic or incorrect role title and empty evidence-reference groups even though the prompt supplied source-backed evidence. The deterministic evidence gate correctly rejected those drafts, but the model-generated role identity was not independently anchored to the canonical experience record. The traces also showed OpenAI's parsed function-call output rejecting schemas because the generated tools were not strict.

## Decision

Keep the evidence gate fail-closed. For each drafted role, resolve cited experience evidence IDs to one source experience and replace title, employer, location, dates, and employment type with that record's metadata before rendering. If validation fails, stop and surface the error; do not make an automatic corrective model call. At the final evidence gate, reject role metadata that no longer matches the cited source. Do not invent missing references or role metadata.

Use OpenAI JSON mode for Pydantic structured outputs rather than function-call auto-parsing. Keep requirement-mapping items explicitly typed and reject unknown fields so malformed mappings fail at the schema boundary.

## Consequences

- The model remains responsible for selecting and writing evidence-backed bullets; deterministic code controls canonical role identity and validates references.
- A role citing evidence from multiple source experiences fails rather than merging employment histories.
- A failed first draft can trigger one additional model call; persistent failures remain visible and stop the pipeline.
- JSON mode provides valid JSON framing, while Pydantic validation remains responsible for contract enforcement.
- Factual claims outside role-bullet references and canonical role metadata remain outside this gate's scope.
