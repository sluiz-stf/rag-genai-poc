"""Download the public maintenance corpus and verify each file against its hash."""

import json
from hashlib import sha256
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "corpus" / "manifest.json"
TARGET = ROOT / "data" / "corpus" / "maintenance"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fetch(manifest=MANIFEST, target=TARGET, get=requests.get):
    documents = json.loads(Path(manifest).read_text(encoding="utf-8"))["documents"]
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    expected = {d["filename"] for d in documents}
    extra = sorted(p.name for p in target.iterdir() if p.name not in expected)
    if extra:
        raise ValueError(f"Files not listed in the manifest: {extra}")
    for doc in documents:
        path = target / doc["filename"]
        if path.exists() and digest(path) == doc["sha256"]:
            continue
        response = get(doc["url"], timeout=60)
        response.raise_for_status()
        if sha256(response.content).hexdigest() != doc["sha256"]:
            raise ValueError(
                f"{doc['id']}: the published file changed. Review it before updating the manifest."
            )
        path.write_bytes(response.content)
    return [target / d["filename"] for d in documents]


if __name__ == "__main__":
    for file in fetch():
        print("Verified", file.name)
