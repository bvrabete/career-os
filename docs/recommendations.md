# Agentic AI and Prompt Architecture Review

## Executive assessment

The CV prompts make a serious effort to demand evidence-only writing, but the system cannot guarantee that every claim in the final CV is supported by the wiki. Today, “zero hallucinations” is an instruction to an LLM, not an enforced system property.

The overall design has sensible pieces: retrieval, strategy selection, structured CV output, an audit, and deterministic rendering. But those pieces do not form a verified evidence chain. A wiki record can be incomplete or wrong; retrieval can omit relevant evidence; the drafter can add unsupported claims; and the auditor can miss them. Nothing in the reviewed flow establishes that each claim in the final document can be traced to a specific wiki source.

## Highest-severity findings

### 1. The final CV has no claim-to-source verification

The drafter is told to use only supplied career entries, projects, notes, profile, and other material. But the output schema has no evidence references, and the code sends rendered text to an auditor rather than validating claims against source records. As a result, there is no machine-checkable way to confirm that every statement is supported.

Relevant files: `src/prompts/cv_gen/drafter_system.txt`, `src/generation/nodes.py` (`node_drafter`).

### 2. The CV prompt itself supplies fixed policies and examples

The prompt hardcodes page and word budgets, role bullet caps, career-stream interpretations, a 15-year cutoff, employment-type labels, and example accomplishments in its schema and examples. Some are editorial rules; others affect how factual material is categorized or framed. It also specifies ASCII output and regional behavior as fixed policy rather than making clear which values come from the wiki strategy.

Relevant file: `src/prompts/cv_gen/drafter_system.txt`.

### 3. Ingestion prompts do not consistently match a verbatim, complete standard

Experience extraction says not to estimate, but also asks for an estimated date form when a date is missing. Generation demands STAR achievements and “metric-backed” results, which can pressure the model to turn sparse source material into a fuller narrative. The merge prompt permits combining claims and asks for “rich, information-dense” bullets. These instructions can encourage inference or change the apparent certainty of source claims.

Relevant files: `src/prompts/ingestion/extraction_experience.txt`, `src/prompts/ingestion/generate_experience.txt`, and `src/prompts/ingestion/merge_experience.txt`.

### 4. The wiki schema is documentation, not a demonstrated validation contract

`llm-wiki.template/schema.md` documents frontmatter and page layouts, but the reviewed generation path reads it as prompt text and falls back to an empty string if the schema file is missing. The shown code does not establish that generated records are validated against a formal schema before becoming trusted input. “Schema-compliant” is therefore largely prompt-driven in this path.

Relevant files: `llm-wiki.template/schema.md`, `src/ingestion/generation.py` (`node_generator`).

### 5. The current ATS audit is neither a factuality validator nor a reliable gate

`node_auditor` evaluates the rendered draft against the JD, skills, and strategy. It can send feedback back to drafting, but it routes to completion after the third pass even if the scorecard still fails. This makes its pass state unsuitable as proof of factuality. The agreed target separates this recruiter/ATS review from the hard evidence check: unresolved factual or provenance failures block export; positioning and JD-fit concerns are returned as a human-review critique and remain warnings.

Relevant files: `src/generation/nodes.py` (`node_auditor`), `src/generation/audit_checks.py`.

### 6. The prompts are not fully generic

The analyzer includes examples and classifications tailored to HR, executive recruiting, and specific job-architecture conventions. The drafter assumes a résumé/CV, named regional strategies, and specific career-stream categories. These may be appropriate for this product, but they are not neutral prompts for arbitrary professions, countries, or document types.

Relevant files: `src/prompts/cv_gen/analyzer.txt`, `src/prompts/cv_gen/drafter_system.txt`.

## Prompt boundary and injection risk

The drafter’s user prompt puts the job description, strategy, candidate evidence, notes, projects, and few-shot examples into one message. The sections are labeled, which helps, but there is no explicit trust boundary treating JD and retrieved text as untrusted data rather than instructions. A malicious or instruction-like passage in a source document or JD could compete with the system prompt. The system prompt’s evidence-only rules reduce this risk; they do not eliminate it.

There is also a substitution hazard in the auditor: it inserts untrusted content using chained string replacements. If an inserted value contains another placeholder such as `{draft_cv}`, a later replacement can modify that inserted value. This is a prompt construction weakness, not proof of an exploitable path, but it is avoidable.

Relevant files: `src/prompts/cv_gen/drafter_user.txt`, `src/generation/nodes.py` (`node_drafter`, `node_auditor`).

## What the prompts do well

The CV drafter explicitly prohibits invented metrics, roles, dates, certifications, and skills; it distinguishes verified skills from JD requirements; and it warns against copying contradictory eligibility language from the job description. The ingestion experience prompt emphasizes source integrity, `sources` metadata, and completeness. These are useful guardrails and are more specific than generic “be accurate” language.

The gap is between good instructions and enforced guarantees. The drafter can obey them most of the time and still produce a plausible unsupported claim; the current auditor can then pass it.

## Recommended priorities

1. **Make evidence traceability part of the output contract.** Have the drafter return each claim with one or more wiki record identifiers and supporting text spans. Validate those references in code, then render only claims that pass. Citations can stay out of the final CV while remaining in an audit artifact.
2. **Treat ingestion as extraction, not enrichment.** Preserve source wording or attach source spans to extracted facts. Store inferred or normalized values separately, with explicit confidence/status and provenance. Do not require STAR structure or metrics when the input does not provide them.
3. **Validate wiki records before writing and before retrieval.** Enforce required fields, types, allowed enums, and source references with a real validator. Do not treat “model output matches a prompt schema” as validation.
4. **Separate factual validation from recruiter review.** Make deterministic claim-to-source validation the export gate. Keep the fresh HR/ATS critique advisory, persist the full critique, and report its path; a low positioning score alone does not block a factually validated CV.
5. **Separate trusted instructions from untrusted content.** Use structured message boundaries or robust serialization for JD and wiki text; avoid interpolating arbitrary content into prompt templates with sequential `.replace()` calls.
6. **Move product-specific policy out of generic prompts.** Keep page budgets, regional behavior, career tracks, and employment rules in validated configuration or strategy records, and make prompts refer to those resolved values.

## Conclusion

The repo has thoughtful anti-hallucination prompt language, but it does not yet support the claim that all generated CV content is guaranteed to come from verified `llm-wiki` facts. The highest-value improvement is provenance-bearing output plus deterministic validation before rendering, rather than adding another warning to the prompt.

## Recommendations for the `llm-wiki` structure

The wiki is a useful storage structure, but it needs stronger provenance and uncertainty fields to support the requirement that CV claims come from wiki facts.

1. **Attach source evidence to each claim, not just each page.** The current `sources` field identifies source files but does not show which passage supports a specific date, metric, skill, or achievement. Add claim-level source references, ideally with page/section or text span.
2. **Distinguish reported facts from inferred or normalized values.** For example, an estimated date should be marked as estimated and retain its original wording. Do not store it as though it were a verified exact date.
3. **Record conflicts instead of silently merging them.** If sources disagree on a title, date, location, or metric, preserve both claims with their sources and mark the field unresolved until reviewed.
4. **Use explicit status for claims**, such as `verified`, `inferred`, `estimated`, or `disputed`. CV generation should use only approved statuses by default.
5. **Separate raw evidence from the polished narrative.** Keep source-faithful extracted facts available alongside generated STAR prose, so a later merge or CV draft does not mistake narrative expansion for source evidence.
6. **Add a machine-validated schema.** `schema.md` documents the format, but the ingestion path should validate required fields, types, enums, dates, and source references before writing or using entries.

A possible achievement record shape is:

```yaml
- id: achievement-001
  claim: "Reduced p99 latency from 1.2s to 85ms."
  status: verified
  sources:
    - file: "performance-review.pdf"
      page: 4
      excerpt: "..."
```

The exact fields should reflect what the source parsers can reliably capture. Every CV-eligible claim should have a traceable source and a clear confidence/status. Without that, the system can ask the model to be careful, but it cannot reliably tell whether a claim is supported.

## Proposed generation architecture: structured data through the pipeline

The generation pipeline should keep a validated `StructuredCVDocument` as its canonical state until export. Markdown, DOCX, and PDF are output formats, not intermediate representations.

### Current concern

The current path asks for JSON, parses it, and immediately renders it to Markdown. The refiner measures that Markdown, the compressor may consume structured data and renders Markdown again, and the auditor reviews the rendered draft. `parse_and_render_structured_cv` also accepts normalized Markdown when the response is not recognized as a structured document, so the drafter can return only `draft_cv` and downstream stages can continue without `structured_cv`. On recognized structured output, `compress_structured_cv_deterministically` slices role bullet lists to fixed caps before rendering; this can remove claims without a relevance decision or removal manifest. Separately, `node_compressor` catches any error resolving the configured `COMPRESSION` model and tries the `REFINEMENT` model, changing the configured step silently.

Relevant files: `src/generation/nodes.py` (`node_drafter`, `node_refiner`, `node_compressor`, `node_auditor`) and `src/generation/cv_renderer.py` (`parse_and_render_structured_cv`, `compute_structured_cv_metrics`).

### Target flow

1. Retrieve wiki evidence with stable record and claim identifiers plus provenance.
2. Draft a typed `StructuredCVDocument`; do not render it.
3. Validate its schema, required fields, dates, enums, and claim-to-evidence references. Invalid output is an error that must be surfaced or explicitly retried.
4. Measure structured content directly: section text lengths, word counts, bullet counts, per-role counts, and evidence coverage. These are content-budget signals, not guarantees of page count.
5. Refine or compress the structured document by explicit relevance and content-budget rules. Preserve evidence links and return a change report listing removed or changed claims.
6. Run structural, timeline, provenance, and content-budget validation in code. Block export on unresolved evidence failures. Then run a fresh HR/ATS review against the JD and relevant strategy; persist the complete critique as advisory output rather than treating its score as factual proof or an export gate.
7. Render the validated final structure once, at the export boundary, into Markdown, DOCX, and/or PDF. Run format and page-layout checks on those rendered artifacts as separate output validation.

The core invariant is: **the structured CV is the canonical pipeline state; renderers are output adapters and rendered documents never feed back into generation or compression.**

Word counts and character counts can be computed without Markdown. They cannot reliably predict exact page count because pages also depend on fonts, margins, line wrapping, spacing, and template choices. Use structured content budgets during refinement and a final layout check after rendering. If the rendered CV exceeds its target, export it and report a warning with the observed page count when available; the page target is not an export blocker.

### Fail-fast policy: no silent fallback paths

Fallbacks that disguise invalid output or continue with a different behavior should be removed. In particular:

- Require a typed structured document at every generation stage. If the drafter's JSON is malformed or incomplete, fail or perform an explicit bounded retry of the same contract; do not carry a Markdown-only draft into a structured pipeline.
- Remove silent bullet slicing. Compression must preserve claim identifiers and produce a change manifest that records each retained, combined, or omitted claim and its reason. If compression fails, surface the failure rather than substituting unreviewed content loss.
- Keep factual evidence validation as the export gate. A maximum HR/ATS review iteration count may end the review with a critique, but it must not label a failed critique as a pass; the critique remains advisory and is included with the output.
- Do not silently substitute another model, prompt, strategy, or pipeline step when configuration or invocation fails. Any retry must be explicit, bounded, observable, and retain the same contract; a different provider/model requires an explicit user/system policy.
- Do not treat missing optional fields as invented defaults when those fields affect factual content or strategy. Validate required configuration and fail with the missing value named.

Retries are not fallbacks when they repeat the same declared operation under a bounded retry policy and report the final failure. An alternate model is allowed only when configured for that step and failure class; the `COMPRESSION` step must not silently borrow `REFINEMENT` configuration. Any permitted alternate result must pass the same typed-output and evidence checks as the primary result.

## Recommended implementation sequence

The following sequence reflects the decisions already settled below and keeps each milestone reviewable:

1. **Define stable evidence and claim identifiers.** Extend the wiki-facing record model and retrieval payload with claim IDs, source IDs/spans, and explicit status. Define migration behavior for existing wiki entries before making provenance mandatory.
2. **Make generation structured end to end.** Add evidence references and internal claim IDs to the CV model and state. Remove Markdown fallback and silent deterministic bullet slicing from the draft path. Render only after the final structured document passes validation.
3. **Add deterministic validation and manifests.** Validate schema, required fields, timeline, evidence references, conflicts, and content budgets in code. Persist each step's inputs, model/config, evidence selections, omissions, and validation results in the dossier.
4. **Make compression auditable.** Compress only evidence-linked claims and return retained/combined/omitted decisions with reasons. Revalidate every revised claim; unresolved evidence failures block export.
5. **Separate export from HR review.** After validation, export the CV and run the fresh HR/ATS review. Persist the complete critique in the dossier and a separate Markdown artifact, and print its output path in the CLI.
6. **Extend benchmarking separately.** Add per-step, multi-scenario comparisons against fixed JD/wiki/strategy snapshots. Keep production model selection under the active config; benchmark results inform a user-selected config and never trigger runtime model substitution.

## Decisions clarified during architecture discussion

These decisions refine the proposed flow above and should guide the implementation design.

### Evidence selection and context building

- Do not pass the full wiki to every LLM step. Each step builds a context specific to its responsibility.
- Select evidence per employment using semantic LLM assessment rather than keyword matching alone. Compare each achievement against the JD requirements, recognize acronyms and equivalent definitions as direct matches, and identify adjacent/transferable capabilities separately.
- The first evidence-selection pass is recall-oriented and may return more evidence than fits the final CV. It scores and annotates evidence; it does not make the final page-budget cuts.
- Each requirement has distinct internal fields for underlying capability coverage, direct match, and hard-gate likelihood. Transferable evidence receives partial credit, never the same mark as direct experience. A hard-gate classification needs explicit rationale and confidence; regional strategy must not imply that an employer accepts substitutions.
- The drafter receives the selected evidence pool plus compact, source-backed metadata for every employment record. Metadata supports a coherent timeline even for roles with no selected achievements. Detailed achievement text is sent only for relevant evidence. Regional strategy supplies presentation and page-budget rules.
- The drafter makes the final relevance and compression choices from this larger evidence pool. It returns an internal manifest of evidence retained, combined, or omitted, with reasons and evidence IDs.
- When transferability matters, the CV explains it using verified experience and mechanisms in the relevant role or summary. It never presents the adjacent tool as a skill the candidate has used. Whether the candidate lacks a skill is distinct from whether the wiki contains evidence for it.

### Validation and HR review

- Evidence validation is a separate step before HR review. It checks each factual CV claim against its linked wiki evidence and detects unsupported or conflicting claims.
- A failed evidence check can return precise claim IDs and reasons to the same drafter for a bounded correction. The retry/revision limit is configuration-driven. If validation still fails, do not export a CV; persist the failure and conflicting evidence for human review of the wiki.
- HR review is a separate, fresh review of the CV against the JD and relevant regional/track strategy. It does not receive the full wiki or internal match scores. It returns the full critique for human review.
- HR review findings about positioning or JD fit are warnings. The CV may still be generated, and the HR output accompanies it for human judgment. Any revision made in response to HR feedback must pass evidence validation again before export.
- No additional LLM peer-review stage is planned before HR review. Run structural, schema, timeline, provenance, and content-budget validation in code before the HR review.

### Manifests, retries, and persistence

- Every LLM decision/context-building step records a structured manifest sufficient to trace its inputs, evidence IDs, match labels/scores, selections, omissions, rationale, model/configuration, and validation status.
- Persist manifests, validation results, and the complete HR critique in the application dossier (for example, `context.json`) alongside the generated CV artifacts.
- Also write the full HR critique as a separate Markdown file in the configured output directory. The CLI must notify the user of the critique file path. The naming convention remains to be decided.
- Retry and alternate-model triggers are configured per step; there is no universal fallback rule. Technical errors use status-specific retries. An alternate model is used only when that step's configuration explicitly permits it, and its result must pass the same contract and evidence validation.
- An unresolved factual/evidence failure blocks CV export. An unresolved HR positioning concern is reported as a warning and does not by itself block export.

### Model configuration and benchmarking

- Production model/provider selection is controlled only by the active config file. CV generation must not dynamically substitute a model or provider based on benchmark results.
- The system may use multiple configured providers, including local LLMs. Retry and alternate-provider behavior remains explicitly configured per step and per failure class.
- Model/cost optimization is a separate, user-run benchmark workflow. A scenario consists of a job description, a fixed wiki snapshot, and a regional strategy. The benchmark should compare candidate models/providers per step and across these scenarios; each user reviews results and chooses the production config that fits their quality, latency, and cost priorities.
- The existing `src/tools/cv_bench.py` benchmark currently compares complete pipeline runs across config files for a job description, computes draft metrics, and optionally runs a blind pairwise judge. It does not isolate model assignments by individual step. Per-step, per-scenario comparison is a required extension, not a current capability.
