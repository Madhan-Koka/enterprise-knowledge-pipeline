FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-postgres.txt requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements-postgres.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY sql ./sql
COPY data/sample_docs ./data/sample_docs

RUN pip install --no-deps .

EXPOSE 8000

CMD ["uvicorn", "knowledge_pipeline.api:app", "--host", "0.0.0.0", "--port", "8000"]
