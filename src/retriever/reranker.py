from functools import lru_cache


@lru_cache
def model():
    from sentence_transformers import CrossEncoder

    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", trust_remote_code=False)


def rerank(question, docs):
    if not docs:
        return []
    scores = model().predict([(question, d["text"]) for d in docs])
    return [
        d
        for _, d in sorted(
            zip(scores, docs, strict=True),
            key=lambda pair: float(pair[0]),
            reverse=True,
        )
    ]
