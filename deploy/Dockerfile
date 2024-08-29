# gateway image only; triton container is pulled from nvcr.io
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1     PYTHONUNBUFFERED=1     PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update  && apt-get install -y --no-install-recommends curl  && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src ./src
COPY pyproject.toml ./

EXPOSE 9000
HEALTHCHECK --interval=15s --timeout=3s --retries=3   CMD curl -fsS http://localhost:9000/healthz || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "9000", "--workers", "2"]
