# ADR-001: Use PostgreSQL with pgvector as the vector store

Status: Accepted by Stênia Luiz Santos on 2026-12-30.

## Context

The copilot must combine manual passages with structured assets, failures and work orders. The current store is ChromaDB, which holds passages only.

## Decision

Move to PostgreSQL with pgvector in delivery B. Run it locally with Docker Compose.

## Reasons and consequences

- Passages and operational data share one database, with SQL filters and joins.
- No retrieval quality gain is expected from the store itself. With the same embeddings and k, results should be close to ChromaDB. The benchmark must test this.
- Embeddings change first and the store second, so each effect can be measured.
- PostgreSQL adds a local service to operate on a 16 GB machine.

## Alternatives

- Keep ChromaDB: simpler, but it needs a second database for operational data.
- AlloyDB or Vertex AI Vector Search: rejected for v1 because of recurring cost.
