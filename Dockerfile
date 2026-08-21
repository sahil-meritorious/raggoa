FROM python:3.11-slim

WORKDIR /app

# System deps for faiss / torch CPU wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY scripts/ ./scripts/
COPY frontend/ ./frontend/
COPY .env.example ./.env.example

# data/ and indexes/ are populated by scripts/download_dataset.py +
# scripts/build_index.py -- mount them as volumes (see docker-compose.yml)
# rather than baking a multi-GB dataset/index into the image.
RUN mkdir -p data/raw data/cache indexes logs

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
