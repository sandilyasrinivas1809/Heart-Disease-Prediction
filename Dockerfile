# Serving container for the heart disease prediction API
FROM python:3.12-slim

WORKDIR /app

# install dependencies first so Docker layer caching kicks in on code changes
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# inference code + trained pipeline only — no training/tracking stack
COPY src/data_loader.py src/predict.py src/api.py src/
COPY models/heart_disease_pipeline.joblib models/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
