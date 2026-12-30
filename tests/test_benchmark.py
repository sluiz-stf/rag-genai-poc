import json
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

import chromadb
import pytest

from src.eval import benchmark as b
from src.ingest.fetch_corpus import MANIFEST, fetch


def chunk(source, page, text=""):
    return {"text": text, "metadata": {"source": source, "page": page}}


def item(source, *alternatives):
    return {
        "source": source,
        "any_of": [{"page": p, "quote": q} for p, q in alternatives],
    }


EVIDENCE = [
    item("a.pdf", (1, "blue seal"), (2, "blue seal")),
    item("b.pdf", (9, "red")),
]


def test_recall_counts_evidence_items_once():
    chunks = [chunk("a.pdf", 1), chunk("a.pdf", 2), chunk("b.pdf", 8)]
    assert b.recall(chunks, EVIDENCE) == 0.5
    assert b.recall([], EVIDENCE) == 0


def test_recall_ignores_results_after_k():
    assert b.recall([chunk("x", 1)] * 5 + [chunk("a.pdf", 1)], EVIDENCE) == 0


def test_passage_recall_needs_the_quote():
    assert b.recall([chunk("a.pdf", 1, "other")], EVIDENCE, b.has_quote) == 0
    assert b.recall([chunk("a.pdf", 1, "a Blue\n seal")], EVIDENCE, b.has_quote) == 0.5


def test_precision_uses_returned_chunks():
    assert b.precision([chunk("a.pdf", 1), chunk("a.pdf", 3)], EVIDENCE) == 0.5
    assert b.precision([], EVIDENCE) == 0


def test_percentile_nearest_rank():
    values = list(range(1, 21))
    assert (b.percentile(values, 50), b.percentile(values, 95)) == (10, 19)
    assert b.percentile([7], 95) == 7


def test_refusal_rates_are_separate():
    base = {"recall_at_5": 1, "passage_recall_at_5": 1, "precision_at_5": 1}
    rows = [
        {"category": "direct", "abstained": False, **base},
        {"category": "direct", "abstained": True, **base},
        {"category": "unanswerable", "abstained": True},
    ]
    summary = b.summarize(rows)
    assert summary["correct_refusal_rate"] == 1
    assert summary["false_refusal_rate"] == 0.5


def test_gold_check_rejects_wrong_page():
    case = {"id": "x", "category": "direct", "evidence": EVIDENCE[1:]}
    b.check_gold([case], {("b.pdf", 9): "is RED"})
    with pytest.raises(ValueError, match="quote"):
        b.check_gold([case], {("b.pdf", 8): "is RED"})


def test_reset_index_replaces_the_collection(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    b.reset_index(client, "bench", "m")
    client.get_collection("bench", embedding_function=None).add(
        ids=["1"], embeddings=[[1.0]]
    )
    b.reset_index(client, "bench", "m")
    col = client.get_collection("bench", embedding_function=None)
    assert col.count() == 0 and col.metadata["hnsw:num_threads"] == 1


def test_pilot_shape():
    cases = b.load_gold()
    sources = {
        d["filename"] for d in json.loads(MANIFEST.read_text("utf-8"))["documents"]
    }
    assert len(cases) == len({c["id"] for c in cases}) == 15
    assert len({c["category"] for c in cases}) >= 4
    assert any(c["category"] == "unanswerable" for c in cases)
    assert all(e["source"] in sources for c in cases for e in c["evidence"])
    assert {c["review"] for c in cases} <= {"pending", "approved"}
    for c in cases:
        if c["category"] == "multi_document_diagnosis":
            assert len({e["source"] for e in c["evidence"]}) >= 2


@pytest.fixture
def manifest(tmp_path):
    doc = {
        "id": "d",
        "filename": "d.pdf",
        "url": "https://example.test/d.pdf",
        "sha256": sha256(b"good").hexdigest(),
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"documents": [doc]}))
    return path


def test_fetch_downloads_once(manifest, tmp_path):
    get = Mock(
        return_value=SimpleNamespace(content=b"good", raise_for_status=lambda: None)
    )
    fetch(manifest, tmp_path / "out", get)
    fetch(manifest, tmp_path / "out", get)
    assert get.call_count == 1


def test_fetch_rejects_changed_file(manifest, tmp_path):
    get = Mock(
        return_value=SimpleNamespace(content=b"bad", raise_for_status=lambda: None)
    )
    with pytest.raises(ValueError, match="changed"):
        fetch(manifest, tmp_path / "out", get)
    assert not (tmp_path / "out" / "d.pdf").exists()


def test_fetch_rejects_unlisted_file(manifest, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "private.pdf").touch()
    with pytest.raises(ValueError, match="manifest"):
        fetch(manifest, tmp_path / "out", Mock())
