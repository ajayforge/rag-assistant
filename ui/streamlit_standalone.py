"""Single-process Streamlit app (no separate API server).
Used for free deployment on Streamlit Community Cloud.

Run locally:  streamlit run ui/streamlit_standalone.py
"""
import os
import sys
from pathlib import Path

import streamlit as st

# make the "app" package importable when this file runs from the ui/ folder
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# On Streamlit Cloud the key comes from Secrets. Locally it comes from .env.
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

from app import config  # noqa: E402
from app.generator import RAG  # noqa: E402
from app.ingest import ingest  # noqa: E402

st.set_page_config(page_title="RAG Assistant")
st.title("RAG Assistant")
st.caption("Ask questions about your documents. Answers include sources.")


@st.cache_resource(show_spinner="Loading models and index. The first run takes a few minutes...")
def load_rag():
    import chromadb

    try:
        client = chromadb.PersistentClient(path=str(config.DB_DIR))
        need_index = client.get_collection(config.COLLECTION).count() == 0
    except Exception:
        need_index = True
    if need_index:
        ingest()
    # Reranker is off here: it did not improve results in my evaluation and it uses a lot of memory.
    return RAG(use_reranker=False)


def show_sources(sources):
    if not sources:
        return
    with st.expander("Sources"):
        for i, s in enumerate(sources, start=1):
            label = "relevance" if s.get("score_type") == "rerank" else "rank score"
            st.write(f"[{i}] {s['source']} | page {s['page']} | {label} {s['score']:.3f}")


if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Upload PDF, TXT or MD", type=["pdf", "txt", "md"])
    if uploaded and st.button("Index file"):
        with st.spinner("Indexing..."):
            config.DATA_DIR.mkdir(exist_ok=True)
            (config.DATA_DIR / Path(uploaded.name).name).write_bytes(uploaded.getvalue())
            ingest()
            load_rag.clear()
        st.success(f"{uploaded.name} indexed")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

try:
    rag = load_rag()
except RuntimeError as e:
    st.error(str(e))
    st.stop()

# ---------- Chat history ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])

# ---------- New question ----------
question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = rag.ask(question)
                st.markdown(result["answer"])
                show_sources(result["sources"])
                st.session_state.messages.append(
                    {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
                )
            except Exception as e:
                st.error(f"Something went wrong: {e}")
