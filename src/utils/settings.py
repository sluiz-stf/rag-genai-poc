import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
MODE = os.getenv("RAG_MODE", "local")
if MODE not in {"local", "openai"}:
    raise ValueError("Set RAG_MODE to local or openai")
RAW = Path(os.getenv("RAG_DOCS", str(ROOT / "examples")))
PATH = os.getenv("CHROMA_PATH", str(ROOT / "data" / "chroma"))
COLLECTION = os.getenv("CHROMA_COLLECTION", "portfolio") + "_" + MODE
MODEL = (
    os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    if MODE == "openai"
    else "word-hash-v1"
)
CHAT = os.getenv("CHAT_MODEL", "gpt-4o-mini")
RERANK = os.getenv("RERANK", "0") == "1"
