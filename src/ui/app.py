import os

import requests
import streamlit as st

api = os.getenv("RAG_API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="Knowledge Desk", page_icon="📚", layout="centered")
st.markdown(
    """<style>
.block-container{max-width:960px;padding-top:3.8rem}
h1{letter-spacing:-.04em!important;font-weight:720!important}
.eyebrow{font-size:12px;letter-spacing:.16em;color:#09736b;font-weight:700}
[data-testid="stForm"]{background:#edf5f3;border:0;padding:22px}
[data-testid="stMetricValue"]{font-size:22px}
</style><div class="eyebrow">STÊNIA LUIZ SANTOS &nbsp; / &nbsp; APPLIED AI LAB</div>""",
    unsafe_allow_html=True,
)
st.title("Knowledge Desk")
st.write("Ask a question and inspect the evidence behind the answer.")
try:
    response = requests.get(api + "/health", timeout=5)
    response.raise_for_status()
    info = response.json()
except requests.RequestException:
    st.error("The API or index is unavailable. Start the API and build the index.")
    st.stop()

a, b, c = st.columns(3)
local = info["mode"] == "local"
a.metric("Answer mode", "Local excerpts" if local else "OpenAI")
b.metric("Indexed passages", info["passages"])
c.metric("Ranking", "Cross-Encoder" if info["rerank"] else "Cosine similarity")
st.caption(
    "Local keyword search returns an exact passage. No LLM is used."
    if local
    else "Questions and retrieved passages are sent to OpenAI. Verify the citations."
)
with st.form("ask"):
    q = st.text_input(
        "Question",
        value="What should I check after a failed pipeline run?",
        max_chars=1500,
    )
    submit = st.form_submit_button("Search documents", type="primary")
if submit:
    st.session_state.pop("response", None)
    if not q.strip():
        st.warning("Enter a question.")
    else:
        try:
            with st.spinner("Searching the index…"):
                r = requests.post(api + "/ask", json={"question": q}, timeout=100)
                r.raise_for_status()
                st.session_state.response = (q, r.json())
        except requests.RequestException:
            st.error("Search failed. Check the API, model and index settings.")
if "response" in st.session_state:
    previous, result = st.session_state.response
    st.subheader("Evidence" if local else "Answer")
    if previous != q:
        st.text(previous)
    if result["abstained"]:
        st.info(result["answer"])
    else:
        st.text(result["answer"])
        for n, s in enumerate(result["sources"], 1):
            with st.expander(f"[{n}]  {s['title']}  ·  Passage {s['section']}"):
                st.text(s["source"] + (f" · Page {s['page']}" if s["page"] else ""))
                st.text(s["snippet"])
    with st.expander("Response metadata"):
        st.json(result)
st.divider()
st.caption("Knowledge Desk   /   FastAPI   ·   ChromaDB   ·   Streamlit")
