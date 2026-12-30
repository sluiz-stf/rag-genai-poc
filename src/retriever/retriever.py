from functools import lru_cache

import chromadb
from chromadb.config import Settings

from src.generator.llm import embed, terms
from src.utils import settings as cfg


@lru_cache
def database():
    return chromadb.PersistentClient(
        path=cfg.PATH, settings=Settings(anonymized_telemetry=False)
    )


def collection():
    col = database().get_collection(cfg.COLLECTION, embedding_function=None)
    if col.metadata.get("model") != cfg.MODEL:
        raise ValueError("Embedding model mismatch")
    return col


def retrieve(question):
    col = collection()
    n = min(8, col.count())
    if not n:
        return []
    result = col.query(
        query_embeddings=embed([question]),
        n_results=n,
        include=["documents", "metadatas", "distances"],
    )
    docs = []
    for text, meta, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
        strict=True,
    ):
        if cfg.MODE == "local":
            words = terms(question)
            if not words or len(terms(text) & words) / len(words) < 0.5:
                continue
        docs.append({"text": text, "metadata": meta, "distance": distance})
    return docs
