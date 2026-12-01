FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    MODEL_DIR=/app/models

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Embedding-modellen (ca. 120 MB) bakes inn i bildet. Feiler nedlastingen,
# bygges appen likevel og kjører fagbasen på rent ordsøk til den er på plass.
COPY scripts/download_model.py scripts/download_model.py
COPY app/__init__.py app/__init__.py
COPY app/kb/__init__.py app/kb/embed.py app/kb/
RUN python -m scripts.download_model || echo "ADVARSEL: embedding-modellen ble ikke lastet ned under bygging"

COPY app app
COPY web web

EXPOSE 8000

# Én prosess: fagbaseindeksen og øktene ligger i minnet.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips '*' --no-server-header"]
