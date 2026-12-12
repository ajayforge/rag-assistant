"""Step 6: Streamlit chat UI that talks to the FastAPI backend.

Terminal 1:  uvicorn app.api:app --reload
Terminal 2:  streamlit run ui/streamlit_app.py
"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="RAG Assistant")
st.title("RAG Assistant")
st.caption("Ask questions about your documents. Answers include sources.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources):
    if not sources:
        return
    with st.expander("Sources"):
        for i, s in enumerate(sources, start=1):
            label = "relevance" if s.get("score_type") == "rerank" else "rank score"
            st.write(f"[{i}] {s['source']} | page {s['page']} | {label} {s['score']:.3f}")


# ---------- Sidebar: upload + clear ----------
with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Upload PDF, TXT or MD", type=["pdf", "txt", "md"])
    if uploaded and st.button("Index file"):
        with st.spinner("Indexing... this can take about 30 seconds"):
            try:
                r = requests.post(
                    f"{API_URL}/upload",
                    files={"file": (uploaded.name, uploaded.getvalue())},
                    timeout=300,
                )
                if r.ok:
                    st.success(r.json()["message"])
                else:
                    st.error(r.json().get("detail", "Upload failed"))
            except requests.exceptions.ConnectionError:
                st.error("API is not running. Start it with: uvicorn app.api:app --reload")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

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
                r = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=120)
                if r.ok:
                    data = r.json()
                    st.markdown(data["answer"])
                    show_sources(data["sources"])
                    st.session_state.messages.append(
                        {"role": "assistant", "content": data["answer"], "sources": data["sources"]}
                    )
                else:
                    st.error(r.json().get("detail", "Request failed"))
            except requests.exceptions.ConnectionError:
                st.error("API is not running. Start it with: uvicorn app.api:app --reload")
