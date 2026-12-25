FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 PORT=8000 FORWARDED_ALLOW_IPS=* \
    FASTEMBED_CACHE_PATH=/app/models \
    OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2 \
    LLM_CACHE_DIR=/tmp/llm-cache

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e ".[serve]"
# Bake the BM25 model into the image so a cold start does not download it.
RUN python -c "from airline_reviews.rag.embed import FastEmbedder; FastEmbedder().sparse"
COPY ui ./ui
COPY reports/forecast.json ./reports/forecast.json

RUN useradd --create-home app && mkdir -p data && chown -R app data models
USER app
EXPOSE 8000
# --fetch downloads the serving bundle (SERVING_REPO) if data/serving is empty.
CMD ["python", "-m", "airline_reviews.api", "--fetch"]
