# syntax=docker/dockerfile:1
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    SC_HOST=0.0.0.0 SC_INDEX_PATH=/data/index.db SC_CORPUS_DIR=/app/corpus
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd --system --uid 10001 app && mkdir /data && chown app /data
COPY corpus ./corpus
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=3)"
# Rebuild the index on start so it always matches the shipped corpus and embedding model.
CMD ["sh", "-c", "seniorcare ingest && exec seniorcare serve"]
