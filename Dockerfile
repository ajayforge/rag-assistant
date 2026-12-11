FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    HF_HOME=/app/.cache/huggingface

# CPU-only PyTorch (much smaller than the default CUDA build)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

# Download the models at build time so the container starts fast
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('BAAI/bge-reranker-base')"

COPY app ./app
COPY ui ./ui
COPY data ./data

# Build the vector database at build time
RUN python -m app.ingest

COPY start.sh .
RUN chmod +x start.sh \
    && useradd -m -u 1000 user \
    && chown -R user:user /app

USER user
EXPOSE 7860
CMD ["./start.sh"]
