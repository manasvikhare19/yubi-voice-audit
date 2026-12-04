FROM python:3.12.0-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml Makefile ./
COPY policies/ ./policies/
COPY src/ ./src/
COPY tests/ ./tests/
COPY README.md SUBMISSION.md AI_AUDIT_LOG.md ./

CMD ["sh", "-c", "pytest && python -m src.cli --n-calls 400 --output-dir outputs"]
