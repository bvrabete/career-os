# CareerOS `cv-gen` Architecture & Node-to-Node Data Contracts

This document specifies the LangGraph execution topology, the **strategy + JD + wiki matching model**, and the **typed Pydantic data handoffs** between every node in `cv-gen` (`src/generation/graph.py`).

> [!NOTE]
> Per [ADR-0001](adr/0001-typed-pydantic-pipeline-and-deterministic-ats-renderer.md) and [ADR-0011](adr/0011-end-to-end-typed-node-handoffs.md), internal pipeline nodes must exchange strongly-typed Pydantic records (serialized via `.model_dump()` in `CVPipelineState`) and keep Markdown/DOCX/PDF formatting strictly in the final rendering stage (`cv_renderer.py`, `docx_generator.py`, `pdf_generator.py`).

---

## 1. End-to-End Pipeline Topology

```mermaid
flowchart TD
    JD["Job Description + Optional Overrides"] --> A["1. analyzer (JD Persona + Strategy + JobRequirement[])"]
    A -->|"AnalyzerOutput + JobRequirement[] + Strategy Slugs"| B["2. retriever (Full Typed Wiki Records, Zero Case-Study Guillotine)"]
    B -->|"Typed Wiki Records + RegionalStrategy + TrackStrategy"| C["3. evidence_mapper (Semantic + Transferable Mapping)"]
    C -->|"JobRequirement[] + Mapped EvidenceItem[]"| D["4. evidence_selector (Knapsack Budget Optimization)"]
    D -->|"SelectionManifest + TailoredLongDraft"| E["5. drafter (Role-Anchored STAR Synthesis)"]
    E -->|"StructuredCVDocument"| F["6. refiner (Budget Guard)"]
    F -->|"Over page/word budget"| G["7. compressor"]
    G -->|"Compressed StructuredCVDocument"| F
    F -->|"Within budget"| H["8. evidence_validator (Deterministic Provenance Gate)"]
    H -->|"Provenance & entailment passed"| I["9. auditor (Advisory HR/ATS Review)"]
    I -->|"review_required & revisions remaining"| J["10. reviser"]
    J -->|"Revised StructuredCVDocument"| F
    I -->|"Completed / max revisions"| K["11. Final Renderers (cv_renderer / docx_generator / pdf_generator)"]
```

---

## 2. How JD Requirements, Strategy & `llm-wiki` Are Matched

1. **Complete JD Deconstruction First (`analyzer`):**
   - `node_analyzer` extracts `AnalyzerOutput` (`target_persona`, `keywords`, `target_role`, `career_stream`, `career_level`, `work_mode`, `employment_contract`, `host_country`, `job_family`, `industry_domain`, `employer_archetype`, `parallel_venture_policy`) **and** weighted `JobRequirement[]` (`priority`: `essential` / `desirable`, `weight`, `category`, `keywords`) before any wiki retrieval begins.
   - Deterministic reconcilers (`reconcile_location_strategy`, `reconcile_track_strategy`) map those axes onto `wiki/strategies/locations/*.md` (`RegionalStrategy`) and `wiki/strategies/tracks/*.md` (`TrackStrategy`).
2. **Untrimmed Typed Wiki Retrieval (`retriever`):**
   - `RegionalStrategy` and `TrackStrategy` govern **timeline selection** (`retrieve_raw_experiences`: `org_culture`, `parallel_venture_policy`, interval-graph de-confliction) and **page/word budget** (`max_pages`, `earlier_career_policy`).
   - All case studies linked to selected experiences are retrieved **without** `[:4]` or `3,500`-char keyword truncation, alongside education, skills, languages, projects, published works, and notes as typed Pydantic records.
3. **Semantic & Transferable-Skill Evidence Mapping (`requirement_mapper` / `evidence_mapper`):**
   - Both role achievements and atomized case-study claims (tagged with `related_experience`) are mapped semantically to `JobRequirement[]` via `map_roles_to_requirements` (capturing direct and transferable-skill matches, not just exact keyword overlap).
4. **Budget-Constrained Knapsack Selection (`evidence_selector`):**
   - `optimize_evidence_selection` selects `EvidenceItem`s maximizing marginal coverage of `JobRequirement`s (`alpha_marginal_coverage * coverage + beta_evidence_quality * impact + gamma_role_calibration * role_score`, penalized for redundancy) within `SelectionConfig.content_budget_words`.
   - Selected items are packaged into `SelectionManifest` and grouped by role into `TailoredLongDraft` (`synthesized_roles` + `selected_non_role_entities`).
5. **Synthesis, Budget Guard, Validation & Review (`drafter` -> `refiner`/`compressor` -> `evidence_validator` -> `auditor`/`reviser`):**
   - `drafter` synthesizes `StructuredCVDocument` citing exact `EvidenceItem.id`s in `bullet_evidence_ids`.
   - `refiner` / `compressor` enforce `max_pages` and `compression_manifest` integrity.
   - `evidence_validator` deterministically blocks export if any role bullet cites an unknown ID, fails numeric entailment, or introduces unselected projects/publications/patents.
   - `auditor` produces `AuditOutput` (`ats_scorecard`, `hr_review_critique`, `hr_review_status`), routing to `reviser` when revisions are needed and permitted.

---

## 3. Node-to-Node Pydantic Data-Contract Matrix

| Edge (`From -> To`) | State Keys | Canonical Pydantic Model(s) | Validation & Invariants |
| :--- | :--- | :--- | :--- |
| **Input -> `analyzer`** | `job_description`, `strategy_override`, `track_override` | Raw CLI/state inputs | Non-empty JD required; missing `config.yaml` / `ANALYSIS` fails fast. |
| **`analyzer` -> `retriever`** | `target_persona`, `primary_keywords`, `target_region`, `target_track`, `career_stream`, `career_level`, `parallel_venture_policy`, etc. | `AnalyzerOutput` (`schemas/cv_models.py`) + reconciled strategy slugs | Validated via `AnalyzerOutput.model_validate`; strategy reconciled against `wiki/strategies/`. |
| **`retriever` -> `requirement_mapper`** | `typed_experiences`, `typed_case_studies`, `typed_projects`, `typed_published_works`, `typed_notes`, `typed_education`, `typed_languages`, `role_bundles`, `strategy_metadata`, `track_strategy_metadata` | `ExperienceRecord`, `CaseStudyRecord`, `AssetRecord`, `EducationItem`, `LanguageItem`, `RoleEvidenceBundle`, `RegionalStrategy`, `TrackStrategy` | **Target invariant:** All experiences and experience-linked case studies pass as typed records without string-wrapping, `## Context` leakage, or `3,500`-char truncation. *(Legacy `list[str]` fields remain transition-only.)* |
| **`requirement_mapper` -> `evidence_selector`** | `requirements`, `candidate_evidence` | `list[JobRequirement]`, `list[EvidenceItem]` (`generation/state.py`) | Every `EvidenceItem` carries deterministic `id`, `source_ref`, `source_type`, optional `parent_role_slug`, `estimated_words`, and `supports: list[RequirementSupport]`. |
| **`evidence_selector` -> `drafter`** | `selection_manifest`, `long_draft` | `SelectionManifest`, `TailoredLongDraft` (`schemas/evidence_models.py`, `generation/state.py`) | `TailoredLongDraft.synthesized_roles` groups each role's selected experience + linked case-study evidence with `Evidence ID`s. |
| **`drafter` -> `refiner`** | `structured_cv`, `draft_cv` | `StructuredCVDocument` (`schemas/cv_models.py`) | Parallel `bullets` and `bullet_evidence_ids` per role; no premature list-marker stripping that corrupts text. |
| **`refiner` <-> `compressor`** | `structured_cv`, `compression_count` | `StructuredCVDocument` (with `compression_manifest: list[CompressionDecision]`) | Word/bullet/line budget checked against `RegionalStrategy.max_pages`; `compressor` records every compressed/merged claim. |
| **`refiner` -> `evidence_validator`** | `structured_cv`, `selection_manifest`, `long_draft`, `typed_experiences` | `StructuredCVDocument`, `SelectionManifest`, `TailoredLongDraft` | Deterministic gate: checks `bullet_evidence_ids`, numeric entailment, non-role provenance (`project`, `patent`, `publication`), and canonical role metadata. |
| **`evidence_validator` -> `auditor`** | `structured_cv`, `evidence_validation` | `StructuredCVDocument` | Blocks export on any provenance mismatch before HR/ATS review. |
| **`auditor` <-> `reviser`** | `ats_scorecard`, `hr_review_critique`, `hr_review_status`, `structured_cv` | `AuditOutput` (`schemas/cv_models.py`), `StructuredCVDocument` | `reviser` preserves locked `SelectionManifest` evidence IDs and routes back to `refiner`. |
| **Output -> Renderers** | `structured_cv`, `pdf_template`, `docx_template` | `StructuredCVDocument` | Final-stage formatting only (`cv_renderer.py`, `docx_generator.py`, `pdf_generator.py`). |

---

## 4. Documented Architectural Gaps Being Resolved

1. **String-Wrap / Regex-Unparse Handoff (`retriever` -> `requirement_mapper`):** `node_retriever` currently wraps `experiences`, `case_studies`, `projects`, `published_works`, and `notes` into `--- ENTRY ---` strings (`list[str]`), and `node_requirement_mapper` regex-parses them back apart—causing `## Context` timeline bullets to leak as achievements and dropping `related_experience` structure.
2. **Premature Retrieval Truncation of Case Studies:** `retrieve_and_score_case_studies` currently caps at `[:4]` globally using `primary_keywords` overlap and truncates at `3,500` characters *before* `REQUIREMENT_MAPPING` extracts `JobRequirement`s.
3. **Split JD Analysis:** `AnalyzerOutput` runs in `analyzer` (before `retriever`), while `JobRequirement[]` extraction (`extract_requirements_from_jd`) runs in `requirement_mapper` (after `retriever`), forcing `retriever` to rely on `primary_keywords` instead of structured JD requirements.
