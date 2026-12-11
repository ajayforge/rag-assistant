"""Quick retrieval test: python -m app.search "your question" """
import sys
import chromadb
from sentence_transformers import SentenceTransformer

from app import config


def search(query, k=config.TOP_K):
    model = SentenceTransformer(config.EMBED_MODEL)
    client = chromadb.PersistentClient(path=str(config.DB_DIR))
    col = client.get_collection(config.COLLECTION)
    # bge models work best with this prefix on queries
    q = model.encode(
        "Represent this sentence for searching relevant passages: " + query,
        normalize_embeddings=True,
    ).tolist()
    res = col.query(query_embeddings=[q], n_results=k)
    return list(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]))


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is this document about?"
    for text, meta, dist in search(question):
        print(f"\n[{meta['source']} p{meta['page']}] distance={dist:.3f}")
        print(text[:300])
