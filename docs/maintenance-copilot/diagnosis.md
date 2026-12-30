# Technical diagnosis of Knowledge Desk

Baseline: tag `v0-knowledge-desk`.

## Reuse

| Component | File | Decision |
| --- | --- | --- |
| PDF, HTML, Markdown and text parsing with page numbers | `src/ingest/parse_docs.py` | Reuse unchanged |
| 300-word passages with 40 words of overlap | `src/ingest/chunking.py` | Reuse unchanged |
| Refusal when evidence is missing | `src/api/main.py` | Reuse. Measured by the benchmark |
| Prompt that treats documents as untrusted data | `src/generator/prompt.py` | Reuse in later deliveries |
| Word-hash retrieval | `src/generator/llm.py` | Keep as the free baseline |

## Gaps

| Gap | Consequence | Planned |
| --- | --- | --- |
| Settings are read once at import | Two configurations cannot run in one process | B |
| Embeddings and generation are tied to OpenAI | Providers cannot be swapped one at a time | B |
| The evaluator reported only pass or fail | Retrieval quality was unknown | Done in A |
| Citation checks validate the number, not the claim | An answer can cite a passage that does not support it | D |
| No user roles | Approval rules cannot be tested | C |

## What the baseline shows

Figures come from the [provisional results](results/baseline-local.md). A one-off inspection of the full ranking explained the misses:

1. **The refusal filter discards correct evidence.** A passage must contain half of the question terms. In MC-08 the correct pump page ranked first but covered only 33% of the terms, so the system refused. MC-09 was refused for the same reason.
2. **Vocabulary mismatch.** In MC-06 "spare motor" and "protect" do not match the wording of the manual. The correct page ranked 12th.
3. **PDF extraction damages formulas.** In MC-01 "Polarization Index" is extracted as `Index onPolarizati`, and the correct page ranked 19th. Better embeddings may not fix this one.
4. **Correct refusals depend on the same filter.** Among the unanswerable questions, the best passage covered 43% of the terms, close to the 50% threshold. Four questions are too few to call refusal reliable.

5. **Default approximate search is not repeatable.** See [benchmark method](benchmark.md#repeatability). Delivery B must control for this when it compares ChromaDB with pgvector.

The 50% threshold was not tuned after seeing these results.
