# RAG Assistant

Document question answering with hybrid retrieval, an LLM, and source citations.
Upload a PDF, TXT or MD file, ask a question, and get an answer with the pages it came from.
If the answer is not in the documents, the assistant says it does not know.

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
- **Container:** Dockerfile included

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

Hybrid search was the best or tied-best method in every run. The reranker did not improve results on this test set.

Chunk size comparison (hybrid):

| Chunk size / overlap | Hit@1 | Hit@4 | MRR |
|---|---|---|---|
| 500 / 75 | 0.67 | 0.94 | 0.77 |
| 800 / 120 | 0.67 | 1.00 | 0.80 |
| 1200 / 180 | 0.83 | 0.94 | 0.89 |

Limits: small test set (18 questions, 1 document), keyword-based matching, and larger chunks are more likely
to contain a keyword by chance. This evaluates retrieval only, not answer quality.

## Live demo

(add link after deployment)

The live demo runs the same retrieval and generation code in a single Streamlit process
(`ui/streamlit_standalone.py`) with the reranker turned off, because it did not improve results in the evaluation.

## Run locally

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key" > .env
python -m app.ingest
uvicorn app.api:app --reload            # terminal 1
streamlit run ui/streamlit_app.py       # terminal 2
```

## Docker (Dockerfile included, local build not yet verified)

```
docker build -t rag-assistant .
docker run --rm -p 7860:7860 --env-file .env rag-assistant
```

The Groq API key is passed at run time and is never stored in the image.
