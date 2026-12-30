"""Use selector sockets for local Streamlit sessions on Windows / Python 3.11."""

import asyncio
import runpy

if __name__ == "__main__":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    runpy.run_module("streamlit", run_name="__main__", alter_sys=True)
