FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY database/neo4j/import_graph.py ./database/neo4j/import_graph.py
