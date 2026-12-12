"""Step 1-2: load files -> chunk -> embed -> store in ChromaDB."""
import chromadb
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from app import config


def load_file(path):
    """Return a list of (text, page) for one file."""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return [(p.extract_text() or "", i + 1) for i, p in enumerate(reader.pages)]
    return [(path.read_text(encoding="utf-8", errors="ignore"), 1)]


def ingest():
    files = [p for p in config.DATA_DIR.iterdir()
             if p.suffix.lower() in {".pdf", ".txt", ".md"}]
    if not files:
        print(f"No files found in {config.DATA_DIR}")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    model = SentenceTransformer(config.EMBED_MODEL)
    client = chromadb.PersistentClient(path=str(config.DB_DIR))
    col = client.get_or_create_collection(
        config.COLLECTION, metadata={"hnsw:space": "cosine"}
    )

    for path in files:
        ids, docs, metas = [], [], []
        for text, page in load_file(path):
            for j, chunk in enumerate(splitter.split_text(text)):
                ids.append(f"{path.name}-p{page}-c{j}")
                docs.append(chunk)
                metas.append({"source": path.name, "page": page})
        if not docs:
            continue
        embeddings = model.encode(docs, normalize_embeddings=True).tolist()
        # remove old chunks of this file first, so a changed file does not leave stale chunks
        col.delete(where={"source": path.name})
        col.upsert(ids=ids, documents=docs, embeddings=embeddings, metadatas=metas)
        print(f"Indexed {path.name}: {len(docs)} chunks")

    print("Total chunks in DB:", col.count())


if __name__ == "__main__":
    ingest()
