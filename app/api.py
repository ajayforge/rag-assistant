"""Step 5: FastAPI backend.

Run:  uvicorn app.api:app --reload
Docs: open /docs in the browser
"""
import logging
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app import config
from app.generator import RAG
from app.ingest import ingest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("rag-api")

ALLOWED = {".pdf", ".txt", ".md"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading RAG pipeline...")
    app.state.rag = RAG()
    log.info("Ready")
    yield


app = FastAPI(title="RAG Assistant", version="0.1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(req: AskRequest):
    log.info("Question: %s", req.question)
    try:
        return app.state.rag.ask(req.question)
    except Exception as e:
        log.exception("Ask failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    name = Path(file.filename or "").name          # remove any folder path
    if Path(name).suffix.lower() not in ALLOWED:
        raise HTTPException(status_code=400, detail="Only PDF, TXT or MD files are allowed")

    config.DATA_DIR.mkdir(exist_ok=True)
    with open(config.DATA_DIR / name, "wb") as f:
        shutil.copyfileobj(file.file, f)

    log.info("Uploaded %s, re-indexing...", name)
    ingest()
    app.state.rag = RAG()                          # reload so BM25 sees the new chunks
    return {"message": f"{name} indexed"}
