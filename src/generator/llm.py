import re
from functools import lru_cache
from hashlib import blake2s

from src.utils import settings as cfg


@lru_cache
def client():
    from openai import OpenAI

    return OpenAI(timeout=40, max_retries=0)


STOP = {
    "the",
    "is",
    "how",
    "for",
    "can",
    "and",
    "this",
    "with",
    "what",
    "does",
    "are",
    "which",
    "from",
    "when",
    "many",
    "was",
    "who",
    "should",
    "after",
    "that",
    "you",
    "where",
    "why",
    "about",
    "has",
    "our",
    "into",
    "there",
}


def terms(text):
    return set(re.findall(r"\w{2,}", text.casefold())) - STOP


def lexical_vector(text):
    vector = [0.0] * 2048
    for word in terms(text):
        pos = int.from_bytes(
            blake2s(word.encode(), digest_size=4).digest(), "big"
        ) % len(vector)
        vector[pos] += 1
    return vector


def embed(texts):
    if cfg.MODE == "local":
        return [lexical_vector(t) for t in texts]
    return [
        d.embedding
        for d in client().embeddings.create(model=cfg.MODEL, input=texts).data
    ]


def chat_complete(messages):
    response = client().chat.completions.create(model=cfg.CHAT, messages=messages)
    return response.choices[0].message.content or ""
