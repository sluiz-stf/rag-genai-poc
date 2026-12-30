from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests
from fastapi.testclient import TestClient

from src.api import main
from src.eval.evaluate import evaluate, exact_match, f1
from src.index.build_index import build
from src.ingest import parse_docs
from src.ingest.chunking import smart_chunk
from src.retriever import reranker
from src.retriever.retriever import database
from src.utils import settings as cfg

client = TestClient(main.app)


@pytest.fixture(scope="module", autouse=True)
def isolated(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cfg, "PATH", str(tmp_path_factory.mktemp("chroma")))
        mp.setattr(cfg, "MODE", "local")
        mp.setattr(cfg, "MODEL", "word-hash-v1")
        mp.setattr(cfg, "RERANK", False)
        mp.setattr(cfg, "COLLECTION", "test_local")
        database.cache_clear()
        build("examples")
        yield
        database.cache_clear()


def ask(q):
    return client.post("/ask", json={"question": q})


def test_health():
    assert client.get("/health").json()["passages"] == 3


@pytest.mark.parametrize("q", ["  ", "a" * 1501])
def test_validation(q):
    assert ask(q).status_code == 422


def test_sources():
    data = ask("How long are audit logs retained?").json()
    assert (
        "90 days" in data["answer"] and data["sources"][0]["source"] == "retention.txt"
    )


def test_no_hit(monkeypatch):
    mock = Mock()
    monkeypatch.setattr(main, "chat_complete", mock)
    assert ask("lunch menu").json()["abstained"]
    mock.assert_not_called()


def test_rebuild(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "COLLECTION", "test_rebuild")
    (tmp_path / "a.txt").write_text("blue house")
    (tmp_path / "b.html").write_text("<p>green roof</p>")
    assert build(tmp_path) == build(tmp_path) == 2
    (tmp_path / "a.txt").unlink()
    assert build(tmp_path) == 1
    assert ask("blue house").json()["abstained"]


def test_pages(monkeypatch, tmp_path):
    (tmp_path / "a.pdf").touch()
    monkeypatch.setattr(
        parse_docs,
        "PdfReader",
        lambda _: SimpleNamespace(
            pages=[SimpleNamespace(extract_text=lambda: "page")] * 2
        ),
    )
    assert [p["page"] for p in parse_docs.load_raw_docs(tmp_path)] == [1, 2]


def test_windows():
    assert list(smart_chunk("a b c d e", 3, 1)) == ["a b c", "c d e"]


@pytest.fixture
def online(monkeypatch):
    monkeypatch.setattr(cfg, "MODE", "openai")
    monkeypatch.setattr(
        main,
        "retrieve",
        lambda q: [
            {
                "text": x,
                "metadata": {"title": x, "source": x, "doc_id": x, "section": 1},
            }
            for x in ("a", "b")
        ],
    )


def test_ranking(online, monkeypatch):
    monkeypatch.setattr(cfg, "RERANK", True)
    monkeypatch.setattr(
        reranker, "model", lambda: SimpleNamespace(predict=lambda pairs: [0.1, 0.9])
    )
    monkeypatch.setattr(main, "chat_complete", lambda messages: "answer [1]")
    assert ask("q").json()["sources"][0]["title"] == "b"


@pytest.mark.parametrize("answer", ["UNKNOWN", "unsupported", "text [3]"])
def test_rejected_citations(online, monkeypatch, answer):
    monkeypatch.setattr(main, "chat_complete", lambda _: answer)
    assert ask("q").json()["abstained"]


def test_failure(online, monkeypatch):
    monkeypatch.setattr(
        main, "chat_complete", Mock(side_effect=RuntimeError("private"))
    )
    r = ask("q")
    assert r.status_code == 502 and "private" not in r.text


def test_eval_error():
    r = evaluate("src/eval/demo.jsonl", Mock(side_effect=requests.Timeout()))
    assert r["errors"] == 4 and r["passed"] == 0


def test_metrics():
    assert exact_match("Teste!", "teste") == 1
    assert f1("a b", "a c") == 0.5
