FROM python:3.12-slim

WORKDIR /app
ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir --timeout 1200 --retries 10 \
       torch --index-url "${PYTORCH_INDEX_URL}" \
    && pip install --no-cache-dir --timeout 1200 --retries 10 \
       -r requirements.txt
COPY database/neo4j/import_graph.py ./database/neo4j/import_graph.py
COPY database/qdrant/import_embeddings.py ./database/qdrant/import_embeddings.py
