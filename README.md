# RAG Assistant

Document question answering with hybrid retrieval, an LLM, and source citations.
Upload a PDF, TXT or MD file, ask a question, and get an answer with the pages it came from.
If the answer is not in the documents, the assistant says it does not know.

**Live demo:** https://rag-assistant-q3dx7kpzgrp99uph5tjvwk.streamlit.app

The demo may be asleep if nobody has used it for a while. Click the wake-up button and wait about a minute.
It is shared by all visitors, so please do not upload private files.

![Demo](docs/demo.gif)

**Example**

> **Q:** <<paste a real question from your app>>
> **A:** <<paste the real answer with its sources>>

## How it works

```
documents -> chunk -> embed (bge-small) -> ChromaDB
question  -> vector search + BM25 -> RRF merge -> (optional reranker) -> Groq LLM -> answer + sources
```

- **Retrieval:** vector search (BAAI/bge-small-en-v1.5, ChromaDB) + BM25, merged with Reciprocal Rank Fusion
- **Reranker (optional):** BAAI/bge-reranker-base cross-encoder
- **LLM:** Groq (openai/gpt-oss-120b), prompt restricts answers to the retrieved context and asks for citations
- **API:** FastAPI (`/health`, `/ask`, `/upload`)
- **UI:** Streamlit chat with a sources panel
- **Container:** Dockerfile for API and UI in one container (see status below)

## Evaluation

Test set: 18 questions about the "Attention Is All You Need" paper. A question is a hit if one of the
top-4 chunks contains the expected keyword. Run it with `python -m eval.run_eval`.

Chunk size 800, overlap 120:

| Method | Hit@1 | Hit@4 | MRR |
|---|---|---|---|
| vector | 0.67 | 0.83 | 0.75 |
| bm25 | 0.72 | 0.89 | 0.78 |
| hybrid | 0.67 | 1.00 | 0.80 |
| hybrid + rerank | 0.50 | 0.89 | 0.66 |

Hybrid search had the best Hit@4 (1.00) and MRR among the four methods. BM25 was slightly better on Hit@1 (0.72 vs 0.67).
The reranker did not improve results on this test set, so it is off in the live demo.

Chunk size comparison (hybrid):

| Chunk size / overlap | Hit@1 | Hit@4 | MRR |
|---|---|---|---|
| 500 / 75 | 0.67 | 0.94 | 0.77 |
| 800 / 120 | 0.67 | 1.00 | 0.80 |
| 1200 / 180 | 0.83 | 0.94 | 0.89 |

I chose 800 / 120 because it gave the best Hit@4 (1.00), meaning the answer chunk was always in the top 4.
1200 / 180 scored higher on Hit@1 and MRR, but larger chunks are more likely to contain a keyword by chance
and give less precise citations. A larger test set is needed to settle this.

Limits: small test set (18 questions, 1 document), keyword-based matching, and larger chunks are more likely
to contain a keyword by chance. This evaluates retrieval only, not answer quality.

## Deployment

- **Streamlit Community Cloud (live demo):** runs retrieval and generation in one Streamlit process
  (`ui/streamlit_standalone.py`) with the reranker turned off, because it did not improve results in the
  evaluation and it uses a lot of memory.
- **Docker:** runs the FastAPI backend and the Streamlit UI together (`ui/streamlit_app.py`). The reranker is
  enabled by default in this setup.

## Run locally

```
python -m venv venv
source venv/bin/activate          # Windows: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key" > .env
python -m app.ingest
uvicorn app.api:app --reload            # terminal 1
streamlit run ui/streamlit_app.py       # terminal 2
```

## Docker

> **Status:** The Dockerfile is included, but the image build has not been fully verified yet
> (my first build attempt failed on network errors in GitHub Codespaces).
> The live demo runs without Docker on Streamlit Community Cloud.

```
docker build -t rag-assistant .
docker run --rm -p 7860:7860 --env-file .env rag-assistant
```

Then open http://localhost:7860. The Groq API key is passed at run time and is never stored in the image.
Files uploaded in the app are temporary and disappear when the container stops.
To keep your own documents, put them in the `data/` folder and rebuild the image.

## Tech stack

Python, FastAPI, Streamlit, ChromaDB, Sentence Transformers (BGE), BM25, Groq API, Docker

## Future work

- Evaluate answer quality (faithfulness, relevance) with RAGAS
- Larger test set with multiple documents
- Verify and publish the Docker image
- Add an AI agent layer that uses this assistant as a tool
