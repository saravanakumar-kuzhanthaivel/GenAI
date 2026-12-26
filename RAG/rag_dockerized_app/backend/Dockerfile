FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/raguser/.cache/huggingface

WORKDIR /app

# Create an unprivileged runtime user.
RUN groupadd --system raguser && \
    useradd --system --gid raguser --create-home raguser

# Install backend Python dependencies.
COPY backend/requirements.txt /app/backend/requirements.txt
RUN python -m pip install --upgrade pip && \
    python -m pip install -r /app/backend/requirements.txt

# Copy only backend source code. No .env or host storage is copied.
COPY backend/__init__.py /app/backend/__init__.py
COPY backend/app /app/backend/app

# Prepare writable persistent mount points and model cache.
RUN mkdir -p /app/storage/documents /app/storage/faiss_index /app/storage/logs \
    /home/raguser/.cache/huggingface && \
    chown -R raguser:raguser /app/storage /home/raguser

USER raguser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/docs', timeout=3)" || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
