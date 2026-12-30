# Knowledge Desk · Retrieval-augmented question answering

**Stênia Luiz Santos · Applied AI Lab**

A portfolio proof of concept for inspecting the evidence behind a document answer. An engineer troubleshooting a failed pipeline can search a short runbook, inspect its source and check whether the response has enough support.

![Knowledge Desk answering a recovery question using synthetic documentation](docs/knowledge-desk.png)

## Try it without an API key

On Windows with Python 3.11 on PATH, double-click **Iniciar-RAG.cmd**. The first installation requires internet access. On other systems create and activate a Python 3.11 virtual environment, then run:

```sh
python -m pip install -r requirements.txt
python scripts/demo.py
```

Open [Knowledge Desk](http://127.0.0.1:8501) or [API docs](http://127.0.0.1:8000/docs). Stop with Ctrl+C. The launcher always selects the local example index. The Docker alternative is `docker compose up --build` for the local demo.

Try these questions with the three fictional documents in [examples](examples).

| Question | Expected evidence |
| --- | --- |
| What should I check after a failed pipeline run? | Checkpoint and checksum in recovery.md |
| How long are audit logs retained? | 90 days in retention.txt |
| How many reviewers for a release? | Two reviewers in release.md |
| What is the office lunch menu? | Abstain with no sources |

## Design

```mermaid
flowchart LR
    A[PDF, Markdown, HTML, TXT] --> B[Page and section windows]
    B --> C[Embeddings or local word hashing]
    C --> D[(ChromaDB)]
    E[Streamlit] --> F[FastAPI POST /ask]
    F --> D
    D --> G[Top 8 candidates]
    G --> H[Optional Cross-Encoder]
    H --> I[Excerpt or OpenAI answer]
    I --> J[Source list or abstention]
```

- **Local** uses hashed word features, cosine retrieval and a 50% query-term coverage heuristic. The UI returns the top passage verbatim after whitespace normalization. No generative model runs in this mode. Paraphrases can be missed and shared terms can produce false matches.
- **OpenAI** embeds the corpus and questions and passes up to five passages to a chat model. Answers without a numeric citation, with an out-of-range numeric citation or with the explicit UNKNOWN signal are declined. Citation checks verify references, not factual entailment. Sources include all context candidates supplied to the model.
- **Optional ranking** uses a Cross-Encoder to reorder candidates before the final selection. It requires a separate package and model download. No quality or latency gain is assumed.
- **Ingestion** preserves relative filenames, PDF page numbers and passage numbers. Windows contain up to 300 words with 40 words of overlap within a section. PDFs require a text layer. Indexing is a full refresh of one collection. A successful nonempty refresh drops stale passages. Stop readers during updates because batches are not atomic. Use separate collection names for different corpora.

## Run the generative path separately

Only use documents approved for external processing. OpenAI receives document text during indexing and questions and selected context during queries. Charges may apply. Keep the API bound to loopback. It has no authentication.

1. Stop the local launcher. In a virtual environment with requirements installed, copy .env.example to .env, set RAG_MODE to openai and provide OPENAI_API_KEY locally. The default input is examples. Change RAG_DOCS and CHROMA_COLLECTION together to use a separate approved corpus.
2. Optionally install `python -m pip install -r requirements-rerank.txt` and set RERANK=1. The first reranked query downloads cross-encoder/ms-marco-MiniLM-L-6-v2.
3. From the root run `python -m src.index.build_index` and then `python -m uvicorn src.api.main:app`. In a second activated terminal run `python -m streamlit run src/ui/app.py --server.address=127.0.0.1`.

## Maintenance Copilot (in progress)

Knowledge Desk is being extended into an assistant for industrial equipment maintenance. The first delivery adds a corpus of three public manuals and a local retrieval benchmark. No agent or cloud service exists yet.

```sh
python -m src.eval.benchmark
```

The command downloads about 10 MB from official US government sites, verifies the hashes, builds a separate index and writes the [baseline results](docs/maintenance-copilot/results/baseline-local.md). It uses no API key and does not change the demo index. Results are provisional until the gold set is validated. See the [delivery tracker](docs/maintenance-copilot/deliveries.md) and [corpus sources](corpus/SOURCES.md).

## Verification

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python scripts/demo.py --check
```

The HTTP smoke suite checks three source and phrase pairs plus one refusal. It is a small regression fixture, not an accuracy benchmark. Transport errors are recorded separately. For datasets with reference answers, the evaluator also supports normalized exact match and token F1. Run `python -m src.eval.evaluate` against an already running demo API.

For the optional browser test, install Node.js, Microsoft Edge and playwright-core (`npm install --no-save --package-lock=false playwright-core`). Run `python scripts/demo.py --check --browser` with both ports free. This refreshes the screenshot.

Tests use simulated OpenAI and Cross-Encoder outputs. Live model quality, costs, model loading, Docker deployment and access controls require separate validation.
