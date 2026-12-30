from src.generator.llm import embed
from src.ingest.chunking import chunk_document
from src.ingest.parse_docs import load_raw_docs
from src.retriever.retriever import database
from src.utils import settings as cfg


def build(raw_dir=None):
    chunks = [
        c for doc in load_raw_docs(raw_dir or cfg.RAW) for c in chunk_document(doc)
    ]
    if not chunks:
        raise ValueError("No readable documents. Check RAG_DOCS before rebuilding.")
    client = database()
    col = client.get_or_create_collection(
        cfg.COLLECTION,
        embedding_function=None,
        metadata={"model": cfg.MODEL, "hnsw:space": "cosine"},
    )
    if col.metadata.get("model") != cfg.MODEL:
        raise ValueError("Use a new CHROMA_COLLECTION for a different embedding model.")
    stale = set(col.get(include=[])["ids"])
    for start in range(0, len(chunks), 32):
        batch = chunks[start : start + 32]
        texts = [c["text"] for c in batch]
        ids = [c["id"] for c in batch]
        col.upsert(
            ids=ids,
            documents=texts,
            metadatas=[c["metadata"] for c in batch],
            embeddings=embed(texts),
        )
        stale.difference_update(ids)
    if stale:
        col.delete(ids=list(stale))
    return col.count()


if __name__ == "__main__":
    print("Indexed passages:", build())
