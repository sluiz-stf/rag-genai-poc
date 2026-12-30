# Benchmark method

Run `python -m src.eval.benchmark` from the repository root. It forces local mode, checks every gold quote against its cited page, rebuilds a separate index and writes JSON and Markdown to `results/`.

| Metric | Definition |
| --- | --- |
| Recall@5 (page) | Share of required evidence items with a cited page among the first five passages, averaged over answerable questions |
| Recall@5 (passage) | Same, but the retrieved passage must contain the quote |
| Precision@5 | Share of returned passages, up to five, on a gold page. An empty result scores 0 |
| Correct refusal rate | Share of unanswerable questions refused |
| False refusal rate | Share of answerable questions refused |
| Latency P50 and P95 | Nearest-rank percentiles over 20 repetitions per question, measured in process |

## Repeatability

ChromaDB uses approximate search. With its default settings, precision@5 ranged from 21.7% to 24.2% across rebuilds of the same corpus, while recall did not change (measured before the MC-04 correction). The benchmark therefore builds its own index with single-threaded, exhaustive search. Knowledge Desk keeps the default settings, so its results can differ slightly from the benchmark. Quality metrics repeat exactly on the same software versions. Latency varies with the machine.

The benchmark deletes and rebuilds only the collection `maintenance_local` in `data/chroma-maintenance`. It checks both before any deletion and stops if settings loaded earlier point elsewhere, so it cannot replace the Knowledge Desk index.

## Limitations

- Fifteen questions are a pilot. One answerable question moves average recall by up to 9 points, and one unanswerable question moves the refusal rate by 25.
- Claude drafted the questions while reading the source pages, so wording may favor lexical search.
- Precision is a lower bound, because other pages may also be relevant.
- Answer correctness is not measured. Local mode returns only the first passage.
- Latency excludes HTTP, concurrent load and any generative model. It must not be compared with a future agent.
