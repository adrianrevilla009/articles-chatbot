# Online judge (Compose profile "judge"). Build context is the repo root.
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app HOME=/tmp
WORKDIR /app
COPY evals/requirements-judge.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements-judge.txt
COPY shared /app/shared
COPY services/api/api /app/api
COPY evals /app/evals
RUN useradd --create-home --uid 10001 app
USER app
CMD ["python", "-m", "evals.online_judge"]
