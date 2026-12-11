# PolicyPilot API image
#   build:  docker build -t policypilot-api .
#   run:    docker compose up            (see docker-compose.yml)
#
# The data (chunks.jsonl + Chroma vectors) is NOT baked into the image: it is
# mounted from ./data at run time. Re-ingesting then doesn't need a rebuild,
# and the image never contains your documents.

FROM python:3.13-slim

# No .pyc files, unbuffered logs (so `docker logs` shows them immediately)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 1. Dependencies first: this layer is cached until requirements change,
#    so editing code doesn't reinstall every package.
COPY requirements-server.txt .
RUN pip install -r requirements-server.txt

# 2. Application code (only the packages the server imports)
COPY core/ core/
COPY ingestion/ ingestion/
COPY retrieval/ retrieval/
COPY graph/ graph/
COPY server/ server/

# 3. Don't run as root: limits the damage if the app is ever compromised
RUN useradd --create-home --uid 1000 appuser && mkdir -p /app/data && chown -R appuser /app
USER appuser

EXPOSE 8000

# Docker marks the container unhealthy if /health stops answering
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"

# One worker: conversation memory lives in this process (InMemorySaver)
CMD ["uvicorn", "server.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
