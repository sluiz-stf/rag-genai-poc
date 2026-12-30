import re


def smart_chunk(text, max_words=300, overlap_words=40):
    if not 0 <= overlap_words < max_words:
        raise ValueError("Overlap must be smaller than the window")
    words = text.split()
    for start in range(0, len(words), max_words - overlap_words):
        yield " ".join(words[start : start + max_words])
        if start + max_words >= len(words):
            break


def chunk_document(doc):
    sections = re.split(r"(?m)(?=^#{1,6}\s)", doc["text"])
    n = 0
    for section in sections:
        for text in smart_chunk(section):
            n += 1
            meta = {
                "title": doc["title"],
                "source": doc["source"],
                "doc_id": doc["id"],
                "section": n,
            }
            if doc["page"]:
                meta["page"] = doc["page"]
            yield {
                "id": f"{doc['id']}-{doc['page'] or 0}-{n}",
                "text": text,
                "metadata": meta,
            }
