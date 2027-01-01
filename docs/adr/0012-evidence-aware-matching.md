# ADR-0012: Evidence-Aware Matching and Strategy-Controlled Presentation

- **Status:** Proposed — discussion draft
- **Date:** 2026-12-28
- **Related:** [ADR-0004](0004-interval-graph-timeline-deconfliction.md), [ADR-0009](0009-evidence-referenced-cv-claims-and-advisory-hr-review.md), [ADR-0011](0011-end-to-end-typed-node-handoffs.md)

## Context and scope

CareerOS maintains a source-backed career knowledge base and generates a tailored CV for a job description. A cover letter is a possible future output; document conversion completes the intended workflow. Current product focus is CV quality. The knowledge base retains career history; the generated document selects relevant material under the chosen presentation strategy.

Case studies are detailed accounts of work undertaken during a specific role, normally linked through `related_experience`. They can contain the candidate's personal actions, team outcomes, technical context, attribution, work in progress, and explicit limits or unresolved claims. A short experience summary or title alone can miss their most relevant evidence. Sending every full study to every model call may be expensive and can dilute relevant context.

This proposal describes intended behavior, not a claim that the current pipeline implements it or guarantees factual correctness. ADR-0011 proposes typed role-linked evidence; this draft adds matching and presentation principles. The relationship to ADR-0004 must be resolved explicitly before implementation: any timeline adjustment that changes source-backed dates conflicts with the rule below.

## Agreed product principles

1. Strategies may control selection, grouping, ordering, and level of detail; they may not change source-backed facts. This includes role titles, employers, dates, ownership, outcomes, and status. Concurrent roles can be shown separately, grouped while retaining their actual dates, or represented at different levels of detail. A less relevant role may be omitted with that decision recorded; the wiki remains intact.
2. The goal is to avoid hallucinated facts. An evidence reference identifies a supporting source but does not by itself establish semantic entailment, attribution, or completeness. Preserve explicit uncertainty and source conflicts for review.
3. An unsupported or unverified claim must not appear in an exportable CV. Report the exclusion and reason to the user; if omissions materially impair the document, report that too. Distinguish an unsupported claim, which can be excluded and reported, from a failed model call, malformed result, or broken required handoff, which must stop under the fail-fast policy.
4. A job description supplies requirements, not candidate facts. Distinguish direct, partial, transferable, and unsupported evidence. Transferable evidence supports only what the sources establish; it must not be rewritten as experience with an unproven technology or credential.
5. The canonical knowledge base must eliminate avoidable structural, link, tenure, and attribution ambiguity at authoring and pre-flight validation time rather than relying on downstream runtime heuristics to guess on every run. Genuine factual and semantic uncertainty (such as in-progress delivery, bounded shared team attribution, or job-relative evidence fit) remains preserved explicitly.

## Proposed matching design

### Requirement analysis

Extract requirements with traceable job-description text, responsibility and context, explicitly stated priority, required level of ownership, and applicable constraints. Keep employer-stated requirements distinct from model inference. Do not equate every mentioned keyword with a mandatory requirement.

### Canonical knowledge-base input contract

Validate career records deterministically before evidence assessment (`kb-validate`). A whole-vault audit identifies preparation work across the wiki, while each assessment enforces a strict pre-flight gate on the specific role bundle being assessed (so an error in an unrelated role does not block reviewing a clean role). Linked assets (`case_study`, `project`, `patent`, `publication`) must declare canonical frontmatter and maintain link integrity with their parent experiences:

- **Explicit status and attribution (including `unknown`):** Case studies declare canonical `type: case_study`, `delivery_status` (`delivered | in_progress | planned | proposed | mixed | unknown`, requiring `status_notes` when `mixed` or `unknown`), `candidate_attribution` (`primary_author | lead_or_architect | shared_contributor | reviewer_or_sponsor | system_context_only | unknown`, requiring `attribution_notes` when `unknown`), and non-empty `sources`. Explicit `unknown` states prevent migration from pressuring authors to invent certainty when raw sources do not establish ownership or delivery.
- **Canonical separation and enforceable item-level precision:** Case studies separate `## Context & System Overview` from `## Candidate Contributions`, `## Quantified Impact & Results`, and `## Team, Partner & Limitations` (required whenever `candidate_attribution` is an established personal/shared/sponsor role; `## Candidate Contributions` is not forced for `system_context_only` or `unknown`), keeping optional `## Technical Architecture` deep dives intact for Total Recall. When `delivery_status == mixed`, every claim-bearing block (top-level bullet or non-heading prose paragraph; nested sub-bullets inherit their tagged parent unless explicitly overridden) in `## Candidate Contributions` and `## Quantified Impact & Results` must carry an explicit canonical `[status: ...]` tag (including `unknown` where sources do not establish status); when `candidate_attribution == shared_contributor`, every claim-bearing block in `## Candidate Contributions` must carry an explicit canonical `[attribution: ...]` tag. Missing required tags on mixed/shared studies fail pre-flight validation rather than leaving Stage 2A to guess.
- **System-context reference documents (`context_card` as a version-bound discovery aid):** Pure system-architecture whitepapers remain in `wiki/case-studies/` tagged `candidate_attribution: system_context_only` with a structured frontmatter `context_card` (`summary`, `domains`, `key_systems`, `scale_metrics`, `limitations`, and `body_sha256` binding the card to the exact Markdown body hash so edits trigger `STALE_CONTEXT_CARD` in `kb-validate`). Downstream stages consume the `context_card` by default as a compact discovery and context aid—never as proof of absence—record inspection depth (`context_card_only` vs. `full_text`), preserve the full saved study on disk for targeted or full-text drill-down when a requirement is important or uncertain, and deterministically reject citing `system_context_only` passages as personal candidate actions.
- **Authoritative link direction and contribution-vs.-initiative date semantics:** Zero linked case studies on a role is a valid state. The asset's own source-backed frontmatter (`related_experience` / `tenure_scopes`) is authoritative for role membership, while experience frontmatter lists serve as the synced reverse index; repair tooling never infers a new role relationship from a filename or uncorroborated index entry. Initiative or project lifespan (`dates`) is kept distinct from role-specific contribution spans (`contribution_dates` / `tenure_scopes[].contribution_dates`): only declared contribution spans are validated against employment tenure, so an initiative starting before or continuing after employment is not falsely flagged. For patents, the knowledge base records known dates (`filed`, `granted`, and optional source-backed contribution period, which may be unknown even when filing and grant dates are exact) alongside the source-backed relationship between the inventor's contribution and the role; validation checks required fields, links, and internal date consistency (`filed <= granted`) without inferring a tenure conflict solely because filing or grant occurred after employment ended. Publication dates likewise check syntax and links without enforcing employment-end bounds.
- **Structural validation is not factual verification:** `kb-validate` verifies presence, schema types, link resolution, and contribution-date consistency; it cannot prove that a summary, metric, or status is factually true. Canonicalization must remain lossless and source-backed without inventing metrics or attribution, and downstream outputs must preserve original raw `sources` alongside wiki references.

### Role evidence bundles

Associate each canonical role with its role facts, achievements, and all linked case studies. Preserve stable role and source identity, candidate contribution, team/system context, actual dates, measured outcomes, status and limitations. A case study can contain several distinct candidate contributions; do not reduce it to one generic achievement before evaluating relevance. The existence of a link does not prove that the candidate personally performed every system action described.

### Evidence-aware first pass

For each role, make available a compact index with role identity, scope, achievements, and a short source-backed description and identity of every linked case study. Include explicit technologies as discovery signals, not proof of use. Case-study relevance can promote its parent role even if the role title or brief summary appears weak.

Treat the index as a navigation aid, not final factual evidence. Keep its source link and any material attribution or qualification; define how entries are created, refreshed, validated, and handled when missing or stale before implementation. First-pass filtering is a recall-sensitive proposal, not an accepted hard gate. Record which material was inspected in detail and why. Low-confidence matches and important uncovered requirements should trigger additional inspection or explicit review, not silent rejection.

### Detailed assessment and selection

For candidate role bundles, inspect full relevant case studies to assess requirement-to-evidence relationships. Return traceable evidence references, match type, explanation, supported scope, missing elements, and uncertainty. Provide both per-requirement coverage and each role's contribution. An overall score, if used, is a summary and must not hide these assessments.

Select evidence for the CV only after assessment. Consider requirement importance, strength and specificity, actual contribution, role balance, redundancy, and the configured document budget. Record selected, condensed, and omitted evidence and the reason, including where omission removes the only established support for a requirement. The selector and strategy do not invent facts to fill gaps.

A small bundle may be assessed in full immediately; a larger bundle may benefit from the index-first path. The choice, thresholds, cost, and latency are open design questions to be evaluated against recall and quality. No arbitrary fixed study count or truncation threshold is adopted by this ADR.

### Length, coverage, and older roles

The user prefers preserving important supported evidence over enforcing a target length rigidly: when the relevant content does not fit, allow a modest overflow and clearly warn about the actual length and the trade-off. The overflow tolerance and any employer-imposed hard limit remain to be defined through strategy or an explicit user choice; do not assume that every target is a hard limit or invent a universal tolerance. When a hard limit applies, do not claim the document meets it if it does not.

First remove repetition and unnecessary wording. A secondary option is to present older roles more concisely, while preserving source-backed dates, role identity, candidate contribution, and material context. Age alone must not justify removing the only or strongest evidence for an important requirement. Record what was condensed or omitted and report any material loss of requirement coverage. The user can change the strategy or length preference after reviewing the warning.

The strategy defines an editorial target word range, optional preferred page count, whether any page limit is preferred or hard, allowed overflow, and shortening priorities. The selected template is known before drafting and informs the initial word budget; no universal words-per-page conversion is assumed. Per-run user choices can override strategy defaults, including an explicit employer page limit.

Word count is a planning estimate, not proof of rendered page count. Where page length matters, render a preview with the selected template and measure its PDF pages. For a preferred limit, retain stronger relevant evidence when appropriate and warn about measured overflow and any material coverage loss. For a hard limit, report noncompliance and apply the configured shortening priorities; if compliance would materially weaken coverage, report the conflict rather than claiming success. DOCX may repaginate across applications and fonts, so PDF page measurements must not be presented as a guarantee for every DOCX viewer.

The exact configuration fields, template calibration, overflow tolerance, and behavior when a hard limit conflicts with evidence coverage remain open design decisions.

### Draft, validate and present

Carry evidence, attribution, status and limits into drafting. After drafting and every content-changing compression or revision, validate the resulting claims against their sources. Deterministic checks can verify structured contracts, references, dates, and some numeric constraints; semantic support and attribution require additional review and can be uncertain. A model judge is advisory and not ground truth. Final export must follow the agreed unsupported-claim rule above. Keep the candidate's review practical through an understandable selection and issue report.

### HR / ATS feedback and revision

The HR / ATS review is a diagnostic input to a bounded improvement cycle. Retain the human-readable review and represent findings in a structured action list. Each finding identifies the affected claim, role, or job requirement; describes the issue and its impact; identifies any evidence actually reviewed; and specifies whether it calls for a wording change, additional evidence inspection, factual verification, presentation adjustment, or user input. An auditor's statement that a claim is verified is not itself proof.

Route wording improvements to revision with the relevant selected evidence. Route suspected coverage gaps back to the requirement map and available role-linked sources; inspect and validate any newly proposed evidence before changing the selection. Check ambiguous facts against their sources and exclude or qualify claims that cannot be established, reporting unresolved issues. Apply presentation recommendations under the selected strategy, including its length and overflow policy. The reviewer cannot introduce a claim solely through its recommendation.

Begin with one deliberate review-and-revision cycle; the model used at each step remains configurable. This quality-improvement pass is distinct from an automatic retry of a failed call. After a content-changing revision, recheck source support, attribution, requirement coverage, and length. Compare the revised document with the initial draft and coverage plan so an improvement does not silently erase another important supported message. Report remaining unresolved issues rather than repeatedly rewriting to improve a numerical score.

Persist an action record for every recommendation: applied, applied after source inspection, excluded or qualified pending clarification, presentation trade-off or warning, or not applied with its reason. Include references to the evidence used where available. Do not treat the auditor's score or a model judgment as proof of factuality. Verify this loop with deterministic handoff and failure tests and separately evaluate whether source-backed feedback improves quality without sacrificing other evidence.

## Model configuration and cost

Per-step model and provider selection is an existing CareerOS capability and must be preserved. The existing STEPS configuration in `config.openai.yaml` and `config.hybrid-gemini.yaml` specifies the provider and model for each step; supported settings such as reasoning effort remain configurable. Any new matching stages must integrate with this configuration mechanism rather than replace it. This permits less expensive models for suitable indexing or screening and more capable models for decisions where evaluation shows they are needed. Select models and reasoning settings through configuration; do not hardcode a model family or silently substitute another model after failure. Model/provider changes are benchmark choices, separate from a semantic regression baseline. Record the actual configured and provider-reported model identifiers, versions where available, prompt/config versions, token usage and latency to assess cost and reproducibility. A provider model alias or stable label is not automatically an immutable snapshot.

## Validation and open questions

- Construct offline tests for typed handoffs, stable source identity, preservation of dates and attribution, explicit exclusions, error propagation, and case studies promoting otherwise weak role matches. Use controlled model doubles; do not treat them as semantic evidence.
- Build optional model-backed clean and adversarial cases to measure first-pass recall, coverage of critical requirements, factual support, attribution, ambiguity, latency, and cost. Review uncertain outputs and compare repeated runs against an agreed frozen baseline; benchmark model choices separately.
- Define how any runtime index beyond frontmatter `context_card` entries is produced and refreshed; how large candidate-attributed studies are scaled if a single call approaches context limits; what confidence or coverage triggers deeper inspection of `system_context_only` full text; and the conditions for user review.
- Decide how strategies and explicit user overrides select concurrent-role presentation without modifying dates. Resolve ADR-0004's date-clamping language and ADR-0009's advisory-review routing against the approved design before adoption.
- Absence of linked case studies (`0` studies) is a valid state, and broken links, missing required metadata/sections, or undeclared tenure mismatches fail pre-flight validation (`kb-validate`). Define how substantive content contradictions across otherwise schema-valid files are surfaced during assessment review.

## Consequences

The approach can reduce token use while retaining a path to detailed evidence, but first-pass filtering introduces false-negative risk and must be measured. Preserving contribution and qualification details across structured handoffs adds contract and testing work. The proposed flow requires explicit handling for unsupported claims and technical failures; it must not present model scores or reference IDs as proof of truth.
