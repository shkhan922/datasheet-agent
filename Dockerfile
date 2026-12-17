# Serves the API. Build the index and router first (`make build train`) so that
# data/processed and models/router exist; they are copied into the image.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
COPY requirements.txt pyproject.toml README.md ./
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY data/sources.yaml ./data/sources.yaml
COPY data/processed ./data/processed
COPY models ./models
RUN pip install --no-cache-dir -e . --no-deps
EXPOSE 8000
CMD ["uvicorn", "dsagent.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
