FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY classifier ./classifier
COPY router ./router
COPY scripts ./scripts
COPY dashboard ./dashboard
COPY config ./config
COPY data ./data

ENV LITELLM_LOCAL_MODEL_COST_MAP=True

RUN mkdir -p /app/data/models/versions /app/data/training /app/classifier/artifacts

EXPOSE 8000 8501

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
