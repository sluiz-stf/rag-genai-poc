# Maintenance Copilot: delivery tracker

Technical owner and final approver: Stênia Luiz Santos. Reviewers do not change code during a review.

| Delivery | Implements | Reviews | Planned | Status |
| --- | --- | --- | --- | --- |
| A. Corpus and baseline benchmark | Claude | Codex | Weeks 1–3 | Approved on 2026-12-30, merge pending |
| B. Vertex AI and pgvector | Codex | Claude | Weeks 4–6 | Not started |
| C. ADK, MCP and agent | Claude | Codex | Weeks 7–10 | Not started |
| D. Evaluation and results | Codex | Claude | Weeks 11–12 | Not started |
| E. Cloud Run deployment (optional) | Codex | Claude | Later | Not started |

## Acceptance criteria

### A. Corpus and baseline benchmark

- [x] Tag `v0-knowledge-desk` preserves the previous version.
- [x] Third-party PDF removed from the current tree. It remains in Git history.
- [x] [Diagnosis](diagnosis.md) and three ADRs recorded.
- [x] Three public documents with origin, edition, hash and [reuse terms](../../corpus/SOURCES.md).
- [x] 15 pilot questions in four categories, four of them unanswerable.
- [x] One command reproduces the [baseline](results/baseline-local.md).
- [x] Automated tests and the existing Knowledge Desk demo check pass. Cloud cost: zero.
- [x] ADRs approved by the owner.
- [x] [Gold set](gold-set-review.md) accepted by the owner for the pilot, without a case-by-case technical check. Results stay provisional.
- [x] Independent review by Codex completed. Blocking findings B01 and B02 resolved.
- [x] Owner approves the delivery and the push.
- [ ] Owner approves the merge.

### B. Vertex AI and pgvector

- [ ] Pipeline configuration is injectable, so two configurations can be compared.
- [ ] One change at a time: Vertex embeddings on ChromaDB, then the same embeddings on pgvector.
- [ ] Every run reports the metrics of delivery A on the same gold set.
- [ ] Token and call limits stop execution in code. Actual pilot cost is recorded.

### C. ADK, MCP and agent

- [ ] One agent uses fixed, parameterized tools over synthetic assets, failures and work orders.
- [ ] No work order is submitted without human approval, and tests prove it.
- [ ] Each request records tokens, latency and cost.

### D. Evaluation and results

- [ ] Full gold set validated case by case, including the 15 pilot questions. The target is 50 questions with five repetitions, subject to budget.
- [ ] Report covers quality, consistency, refusal, latency and cost, including failed experiments.

### E. Deployment (optional)

- [ ] Scope and cost approved by the owner before any provisioning.

## Budget

The initial limit is R$ 30. The first estimate for B, C and D adds up to R$ 33 (3 + 5 + 25), which exceeds it. The number of experiments in D will be set after the pilot measures real consumption. No paid call runs without the owner's approval.

## Working rules

One delivery at a time. One independent review per delivery, then a check of the fixes only. Only defects, relevant risks and unmet acceptance criteria block progress. Optional ideas go to the backlog. Scope grows only by the owner's decision.

## Backlog

From the Codex review of delivery A:

- BL-01: add Precision@5 with a fixed denominator.
- BL-02: strengthen evidence that depends on tables.
- BL-03: validate duplicate IDs and empty quotes in the gold set.
- BL-04: enlarge the sample of unanswerable questions later.
- BL-05: check permissions for external processing of the documents. **Due before delivery B starts.**

From the diagnosis:

- Delete the placeholder `src/eval/dataset.jsonl`.
- Rename or remove the `init.py` files, which are not package markers.
- Rename the `section` metadata field, which is a passage counter.
- Repair text extraction for formulas and tables in PDFs.
- Decide whether to remove the third-party PDF from Git history.
