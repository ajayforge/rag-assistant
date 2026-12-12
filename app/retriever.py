"""Step 3: hybrid retrieval = vector search + BM25, merged with RRF, then (optionally) reranked.

Test: python -m app.retriever "your question"
"""
import re
import sys

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from app import config

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class Retriever:
    def __init__(self, use_reranker=True):
        self.embedder = SentenceTransformer(config.EMBED_MODEL)
        client = chromadb.PersistentClient(path=str(config.DB_DIR))
        self.col = client.get_or_create_collection(
            config.COLLECTION, metadata={"hnsw:space": "cosine"}
        )

        data = self.col.get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.docs = data["documents"]
        self.metas = data["metadatas"]
        self.id_to_idx = {i: n for n, i in enumerate(self.ids)}

        # An empty knowledge base is allowed: retrieve() then returns no chunks.
        self.bm25 = BM25Okapi([tokenize(d) for d in self.docs]) if self.docs else None
        self.reranker = CrossEncoder(config.RERANK_MODEL) if (use_reranker and self.docs) else None

    def _vector_ranking(self, query, n):
        emb = self.embedder.encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
        res = self.col.query(query_embeddings=[emb], n_results=min(n, len(self.ids)))
        return [self.id_to_idx[i] for i in res["ids"][0]]

    def _bm25_ranking(self, query, n):
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return order[:n]

    @staticmethod
    def _rrf_scores(rankings, k=60):
        """Reciprocal Rank Fusion: returns {chunk index: fused score}."""
        fused = {}
        for ranking in rankings:
            for rank, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
        return fused

    @staticmethod
    def _rrf(rankings, k=60):
        """Same as _rrf_scores, but returns only the chunk indexes, best first."""
        fused = Retriever._rrf_scores(rankings, k)
        return sorted(fused, key=fused.get, reverse=True)

    def retrieve(self, query, top_k=config.TOP_K):
        if not self.docs:
            return []

        n = config.CANDIDATES
        fused = self._rrf_scores([self._vector_ranking(query, n), self._bm25_ranking(query, n)])
        merged = sorted(fused, key=fused.get, reverse=True)[:n]

        if self.reranker:
            scores = self.reranker.predict([(query, self.docs[i]) for i in merged])
            ranked = sorted(zip(scores, merged), reverse=True)
            results = [(i, float(s), "rerank") for s, i in ranked]
        else:
            results = [(i, fused[i], "rrf") for i in merged]

        return [
            {
                "text": self.docs[i],
                "source": self.metas[i]["source"],
                "page": self.metas[i]["page"],
                "score": score,
                "score_type": score_type,
            }
            for i, score, score_type in results[:top_k]
        ]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is this document about?"
    for r in Retriever().retrieve(question):
        print(f"\n[{r['source']} p{r['page']}] {r['score_type']}={r['score']:.3f}")
        print(r["text"][:300])
