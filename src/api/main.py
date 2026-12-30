import re

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.generator.llm import chat_complete
from src.generator.prompt import messages
from src.retriever.reranker import rerank
from src.retriever.retriever import collection, retrieve
from src.utils import settings as cfg

app = FastAPI(title="Knowledge Desk", version="2.0.0")
UNKNOWN = "I could not find enough evidence in the indexed documents."


class QuestionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1500)


class Source(BaseModel):
    title: str
    page: int | None = None
    section: int
    source: str
    doc_id: str
    snippet: str


class AnswerResponse(BaseModel):
    answer: str
    sources: list[Source]
    abstained: bool
    mode: str


@app.get("/")
def root():
    return {"name": app.title, "docs": "/docs"}


@app.get("/health")
def health():
    try:
        count = collection().count()
        if not count:
            raise ValueError()
    except Exception:
        raise HTTPException(503, "Index unavailable. Build the index first.") from None
    return {
        "status": "healthy",
        "mode": cfg.MODE,
        "passages": count,
        "rerank": cfg.RERANK,
    }


@app.post("/ask")
def ask_question(request: QuestionRequest) -> AnswerResponse:
    def decline():
        return AnswerResponse(answer=UNKNOWN, sources=[], abstained=True, mode=cfg.MODE)

    try:
        docs = retrieve(request.question)
    except Exception:
        raise HTTPException(
            503, "Retrieval unavailable. Check the index and embedding service."
        ) from None
    if not docs:
        return decline()
    if cfg.RERANK:
        try:
            docs = rerank(request.question, docs)
        except Exception:
            raise HTTPException(
                503, "Cross-Encoder unavailable. Check optional dependencies and model."
            ) from None
    docs = docs[:5]
    if cfg.MODE == "local":
        answer = docs[0]["text"] + " [1]"
        docs = docs[:1]
    else:
        try:
            answer = chat_complete(messages(request.question, docs)).strip()
        except Exception:
            raise HTTPException(502, "Generation service unavailable.") from None
        if answer == "UNKNOWN":
            return decline()
        ids = re.findall(r"\[(\d+)\]", answer)
        if not ids or any(i not in {str(j + 1) for j in range(len(docs))} for i in ids):
            return decline()
    return AnswerResponse(
        answer=answer,
        mode=cfg.MODE,
        abstained=False,
        sources=[Source(**d["metadata"], snippet=d["text"]) for d in docs],
    )
