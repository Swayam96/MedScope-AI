FROM python:3.10-slim

WORKDIR /app

COPY . /app

RUN pip install --no-cache-dir -r requirements.txt && \
    python -c "from src.helper import MiniLMOnnxEmbeddings; MiniLMOnnxEmbeddings()._load()"

CMD ["gunicorn", "app:app"]
