import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

import requests


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def f1(pred, gold):
    p = normalize(pred).split()
    g = normalize(gold).split()
    matches = sum((Counter(p) & Counter(g)).values())
    return 2 * matches / (len(p) + len(g)) if p and g else 0.0


def exact_match(pred, gold):
    return float(normalize(pred) == normalize(gold))


def evaluate(dataset, post=requests.post):
    counts = Counter(total=0, passed=0, errors=0)
    scores = []
    for row in Path(dataset).read_text(encoding="utf-8").splitlines():
        if not row.strip():
            continue
        case = json.loads(row)
        counts["total"] += 1
        try:
            r = post(
                os.getenv("RAG_API_URL", "http://127.0.0.1:8000") + "/ask",
                json={"question": case["question"]},
                timeout=100,
            )
            r.raise_for_status()
            data = r.json()
            if case.get("abstain"):
                ok = (
                    data["abstained"] is True
                    and data["sources"] == []
                    and bool(data["answer"])
                )
            elif "answer" in case:
                scores.append(f1(data["answer"], case["answer"]))
                ok = not data["abstained"] and bool(
                    exact_match(data["answer"], case["answer"])
                )
            else:
                ok = (
                    not data["abstained"]
                    and any(s["source"] == case["source"] for s in data["sources"])
                    and case["contains"].casefold() in data["answer"].casefold()
                )
            counts["passed"] += int(ok)
        except (requests.RequestException, KeyError, ValueError, TypeError):
            counts["errors"] += 1
    if not counts["total"]:
        raise ValueError("Empty evaluation set")
    return dict(counts, mean_f1=sum(scores) / len(scores) if scores else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="src/eval/demo.jsonl")
    result = evaluate(parser.parse_args().dataset)
    print(json.dumps(result))
    raise SystemExit(int(result["passed"] != result["total"]))
