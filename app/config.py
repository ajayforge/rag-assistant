from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"      # put your PDF / TXT / MD files here
DB_DIR = BASE_DIR / "db"          # ChromaDB saves here

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION = "docs"

CHUNK_SIZE = 800      # characters
CHUNK_OVERLAP = 120
TOP_K = 4

RERANK_MODEL = "BAAI/bge-reranker-base"   # lighter option: "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATES = 20       # how many results each search method returns before merging

GROQ_MODEL = "openai/gpt-oss-120b"   # if you get "model not found", run the model-list command and pick another chat model
