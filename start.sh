#!/bin/bash
# Runs the API (port 8000, internal) and the Streamlit UI (public port) in one container
uvicorn app.api:app --host 0.0.0.0 --port 8000 &

exec streamlit run ui/streamlit_app.py \
  --server.port "${PORT:-7860}" \
  --server.address 0.0.0.0 \
  --server.headless true \
  --server.enableCORS false \
  --server.enableXsrfProtection false
