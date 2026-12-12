# ── Stage 1: dependency installer ────────────────────────────────────────────
# Use a full image to compile any native extensions (e.g. numpy, cryptography).
FROM python:3.12-slim AS builder

WORKDIR /build

# Install system build deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: runtime image ────────────────────────────────────────────────────
# Slim image — only the installed packages, no build tools.
FROM python:3.12-slim AS runtime

LABEL maintainer="Advanced RAG <noreply@example.com>"
LABEL description="Advanced LangChain-First RAG System"

WORKDIR /app

# Non-root user — reduces attack surface for container escape
RUN addgroup --system raggroup && adduser --system --ingroup raggroup raguser

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY main.py         ./main.py
COPY config.yaml     ./config.yaml
COPY src/            ./src/

# Directories that need to exist and be writable by raguser
RUN mkdir -p /app/data/chroma && chown -R raguser:raggroup /app

USER raguser

# HuggingFace model cache — mount as a volume to persist across restarts
ENV HF_HOME=/app/data/hf_cache
ENV TRANSFORMERS_CACHE=/app/data/hf_cache

# Uvicorn runs on 8001 (matches local dev config)
EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')"

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
