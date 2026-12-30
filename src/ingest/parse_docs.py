from hashlib import sha256
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader


def load_raw_docs(raw_dir):
    root = Path(raw_dir).resolve()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or not path.resolve().is_relative_to(root):
            continue
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            pages = (
                (n, p.extract_text() or "")
                for n, p in enumerate(PdfReader(path).pages, 1)
            )
        elif suffix in {".txt", ".md", ".html", ".htm"}:
            text = path.read_text(encoding="utf-8-sig")
            if suffix in {".html", ".htm"}:
                text = BeautifulSoup(text, "html.parser").get_text(separator="\n")
            pages = [(None, text)]
        else:
            continue
        source = path.relative_to(root).as_posix()
        for page, text in pages:
            if text.strip():
                yield {
                    "id": sha256(source.encode()).hexdigest(),
                    "title": path.name,
                    "source": source,
                    "page": page,
                    "text": text,
                }
