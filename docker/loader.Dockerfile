# Image chạy một lần: nạp data/cleaned + data/processed (embedding V1 và V2) vào Postgres, Qdrant, Neo4j.
FROM python:3.12-slim
WORKDIR /app/backend
RUN pip install --no-cache-dir \
    "pydantic>=2.9,<3" "pydantic-settings>=2.5,<3" "asyncpg>=0.29,<1" "qdrant-client>=1.12,<2" \
    "neo4j>=5.20,<7" "pyarrow==22.0.0" "numpy==2.2.6" "scipy>=1.14,<2" "tenacity>=8.5,<10" \
    "tzdata>=2024.1" "pyyaml>=6,<7"
ENV PYTHONPATH=/app/backend/src PYTHONUNBUFFERED=1
CMD ["python", "scripts/load_all.py"]
