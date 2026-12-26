FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1
WORKDIR /app

#the libraries change rarely, so they come first and stay in the cache
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

#the service does not need administrator rights, it only writes to logs/
RUN useradd --no-log-init app && mkdir logs && chown app logs

COPY artifacts/models/fasterrcnn.onnx artifacts/models/
COPY src/ src/
COPY main.py .

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=60s --start-interval=2s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
