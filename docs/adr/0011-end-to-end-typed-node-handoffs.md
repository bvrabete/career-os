# ADR-0011: End-to-End Typed Node Handoffs & Untrimmed Linked Case-Study Retrieval

- **Status:** Proposed
- **Date:** 2026-12-28

## Context
While [ADR-0001](0001-typed-pydantic-pipeline-and-deterministic-ats-renderer.md) standardized Pydantic validation on LLM calls, the node-to-node graph boundary between `node_retriever`, `node_requirement_mapper`, and `node_drafter` continued to wrap wiki Markdown files into synthetic `list[str]` banners (`--- CAREER ENTRY ---`, `--- CASE STUDY ENTRY ---`) and regex-parse them back apart downstream.

This caused three production defects:
1. `## Context` timeline summaries in experience files leaked into achievement bullets.
2. `retrieve_and_score_case_studies` prematurely dropped case studies beyond `[:4]` and truncated bodies at `3,500` characters before `REQUIREMENT_MAPPING`, preventing role-linked case studies from being atomized into STAR role bullets.
3. `CVRoleEntry._coerce_bullets` stripped leading `*` characters from raw Markdown bullets, corrupting `**Bold:**` prefixes.

## Decision
1. **Typed Node-to-Node Contracts:** `node_retriever` -> `node_requirement_mapper` -> `node_evidence_selector` -> `node_drafter` must exchange typed Pydantic records (`ExperienceRecord`, `CaseStudyRecord`, `AssetRecord`, `JobRequirement`, `EvidenceItem`, `SelectionManifest`, `TailoredLongDraft`, `StructuredCVDocument`) as documented in [docs/architecture.md](../architecture.md).
2. **No Premature Case-Study Truncation:** `node_retriever` must retrieve all case studies linked to selected experiences without `[:4]` or `3,500`-character truncation, passing structured sections (`context_summary`, `architecture_points`, `impact_points`, `attribution_notes`) to `node_requirement_mapper` for atomization and semantic requirement mapping onto their `related_experience` parent role.
3. **Formatting Isolation:** Internal pipeline stages operate on clean structured text; Markdown/DOCX/PDF formatting is applied exclusively at final rendering (`cv_renderer.py`, `docx_generator.py`, `pdf_generator.py`), and `CVRoleEntry._coerce_bullets` must not strip `**` bold delimiters.

## Consequences
- Eliminates regex unparsing bugs and `## Context` bullet leakage.
- Ensures all role-linked case studies participate fairly in `REQUIREMENT_MAPPING` and knapsack `EVIDENCE_SELECTION` and are synthesized into STAR bullets under their parent role.
- Requires updating `CVPipelineState` and node tests to pass typed records cleanly.
