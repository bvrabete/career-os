# ADR-0009: Evidence-Referenced Role Claims, Auditable Compression & Advisory HR Review

- **Status:** Accepted
- **Date:** 2026-12-14

## Context

The generation pipeline asked the drafter to use verified wiki records, but selected evidence IDs did not reach role bullets. The structured renderer could instead accept Markdown-only responses, silently slice bullets to match fixed caps, and allow generation to continue without a structured CV. The compressor also substituted the `REFINEMENT` model if `COMPRESSION` model resolution failed. Finally, the HR/ATS reviewer fed critique back into drafting and could report a failed review as success after the iteration limit.

The approved recommendations establish two distinct outcomes: factual provenance failures block export, while recruiter positioning and JD-fit feedback remains advisory and accompanies the generated CV.

## Decision

1. Derive stable evidence IDs from the evidence type, source identity, and exact claim text. Keep the wiki page reference and page-level raw `sources` alongside each selected item. Do not invent a page/section span when the wiki has only page-level provenance.
2. Require structured JSON for CV drafting. Experience and earlier-career bullets must include aligned `bullet_evidence_ids` referencing selected evidence IDs. Reject missing or unknown references.
3. Remove automatic bullet slicing. The compressor returns a `compression_manifest` describing each role-bullet claim as retained, combined, or omitted; omissions require a reason and the manifest must account for input and output bullets.
4. Resolve the compressor only from the configured `COMPRESSION` step. A missing or failing binding surfaces as an error; it does not borrow the `REFINEMENT` binding.
5. Route structured CVs through deterministic role-bullet provenance validation before HR/ATS review. Export requires the validator's explicit role-bullet provenance status.
6. Run the HR/ATS review after that validation, retain its full raw critique and scorecard in the context dossier, and write the critique beside the CV as `<cv-name>_hr_review.md`. The review does not rewrite the CV or block export based on its score.
7. Keep this first implementation scope explicit: evidence validation currently covers experience and earlier-career achievement bullets. It does not yet validate the factual provenance of the summary, contact fields, role metadata, skills, projects, credentials, publications, or languages. Those fields need source-backed claim modeling before the system can claim full-document factual verification.

## Consequences

- Role achievement bullets can be checked against a selected evidence catalog and raw source file references before export.
- Compression decisions remain inspectable, and content loss is no longer hidden by deterministic truncation.
- A Markdown-only drafter response or an invalid evidence reference fails the generation step instead of producing an apparently complete CV.
- The full HR/ATS critique is available to the user without treating an LLM score as proof of factuality.
- Legacy wiki pages without a `sources` entry cannot satisfy the new role-bullet evidence gate until their provenance is repaired.
- Full claim-level wiki schema migration and provenance for non-bullet factual fields remain required follow-up work.
- This decision supersedes ADR-0006's deterministic bullet-slicing and auditor-to-drafter loop where they conflict with provenance-preserving compression and advisory HR review.

## Implementation

- `src/generation/evidence_mapping.py`: stable IDs and page-level source parsing.
- `src/schemas/cv_models.py`: bullet evidence references and compression decisions.
- `src/generation/claim_validation.py`: deterministic citation and manifest checks.
- `src/generation/graph.py` and `src/generation/nodes.py`: validation-before-review workflow.
- `src/generate_cv.py`: export gate and adjacent critique artifact.
