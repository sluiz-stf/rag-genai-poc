import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from socket import socket
from urllib.request import urlopen

os.chdir(Path(__file__).resolve().parents[1])
env = dict(
    os.environ,
    RAG_MODE="local",
    RERANK="0",
    RAG_DOCS="examples",
    CHROMA_PATH="data/chroma",
    CHROMA_COLLECTION="portfolio",
    RAG_API_URL="http://127.0.0.1:8000",
    STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
)


def wait(process, url):
    for _ in range(100):
        if process.poll() is not None:
            raise RuntimeError("Process stopped before startup")
        try:
            with urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.4)
    raise TimeoutError(url)


def run(*args):
    subprocess.run([sys.executable, "-m", *args], env=env, check=True)


if __name__ == "__main__":
    children = []
    try:
        for port in [8000, 8501]:
            with socket() as s:
                s.bind(("127.0.0.1", port))
        run("src.index.build_index")
        for module, args, url in [
            (
                "uvicorn",
                ["src.api.main:app", "--host", "127.0.0.1"],
                env["RAG_API_URL"] + "/health",
            ),
            (
                "scripts.ui_windows" if sys.platform == "win32" else "streamlit",
                [
                    "run",
                    "src/ui/app.py",
                    "--server.address=127.0.0.1",
                    "--server.headless=true",
                ],
                "http://127.0.0.1:8501/_stcore/health",
            ),
        ]:
            children.append(
                subprocess.Popen([sys.executable, "-m", module, *args], env=env)
            )
            wait(children[-1], url)
        if "--check" in sys.argv:
            run("src.eval.evaluate")
            if "--browser" in sys.argv:
                subprocess.run(["node", "scripts/browser.cjs"], check=True)
        else:
            webbrowser.open("http://127.0.0.1:8501")
            while all(c.poll() is None for c in children):
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
            child.wait()
