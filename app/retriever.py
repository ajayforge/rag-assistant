"""Step 3: hybrid retrieval = vector search + BM25, merged with RRF, then reranked.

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
        self.col = client.get_collection(config.COLLECTION)

        data = self.col.get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.docs = data["documents"]
        self.metas = data["metadatas"]
        self.id_to_idx = {i: n for n, i in enumerate(self.ids)}

        self.bm25 = BM25Okapi([tokenize(d) for d in self.docs])
        self.reranker = CrossEncoder(config.RERANK_MODEL) if use_reranker else None

    def _vector_ranking(self, query, n):
        emb = self.embedder.encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
        res = self.col.query(query_embeddings=[emb], n_results=min(n, len(self.ids)))
        return [self.id_to_idx[i] for i in res["ids"][0]]

    def _bm25_ranking(self, query, n):
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return order[:n]

    @staticmethod
    def _rrf(rankings, k=60):
        """Reciprocal Rank Fusion: merge several ranked lists into one."""
        fused = {}
        for ranking in rankings:
            for rank, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
        return sorted(fused, key=fused.get, reverse=True)

    def retrieve(self, query, top_k=config.TOP_K):
        n = config.CANDIDATES
        merged = self._rrf([self._vector_ranking(query, n), self._bm25_ranking(query, n)])[:n]

        if self.reranker:
            scores = self.reranker.predict([(query, self.docs[i]) for i in merged])
            merged = [i for _, i in sorted(zip(scores, merged), reverse=True)]
            score_map = dict(zip(merged, sorted(scores, reverse=True)))
        else:
            score_map = {}

        return [
            {
                "text": self.docs[i],
                "source": self.metas[i]["source"],
                "page": self.metas[i]["page"],
                "score": float(score_map.get(i, 0.0)),
            }
            for i in merged[:top_k]
        ]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is this document about?"
    for r in Retriever().retrieve(question):
        print(f"\n[{r['source']} p{r['page']}] score={r['score']:.3f}")
        print(r["text"][:300])
