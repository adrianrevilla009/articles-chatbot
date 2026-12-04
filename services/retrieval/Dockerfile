# Build context is the repo root (see docker-compose.yml) so the shared/ package is available.
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app
WORKDIR /app
COPY services/retrieval/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
# Optional ML extras (real embedder / cross-encoder). Off by default: the image stays small
# and needs no model download. Build with --build-arg INSTALL_ML=true on a machine with open network.
ARG INSTALL_ML=false
RUN if [ "$INSTALL_ML" = "true" ]; then pip install --no-cache-dir sentence-transformers; fi
COPY shared /app/shared
COPY services/retrieval/retrieval /app/retrieval
RUN useradd --create-home --uid 10001 app
USER app
EXPOSE 8001
CMD ["uvicorn", "retrieval.app:app", "--host", "0.0.0.0", "--port", "8001"]
