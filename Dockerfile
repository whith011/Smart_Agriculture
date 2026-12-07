# Serving image: the API + the promoted model + the small tables it reads.
# Build AFTER the pipeline has produced models/production and data/processed:
#   python -m smart_agri pipeline
#   docker build -t smart-agri-api .
#   docker run -p 8000:8000 smart-agri-api
# Optional PlowPal support: docker build --build-arg WITH_RAG=1 -t smart-agri-api .

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first: this layer is cached until requirements change.
COPY requirements-serve.txt requirements-rag.txt ./
ARG WITH_RAG=0
RUN pip install -r requirements-serve.txt \
    && if [ "$WITH_RAG" = "1" ]; then pip install -r requirements-rag.txt; fi

COPY config.yaml ./
COPY smart_agri ./smart_agri
COPY models/production ./models/production
COPY data/processed/latest.parquet data/processed/weekly_prices.parquet data/processed/county_profiles.parquet ./data/processed/

# Never run as root inside the container.
RUN useradd --create-home --uid 10001 app && mkdir -p /app/data/predictions && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"

CMD ["uvicorn", "smart_agri.serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
