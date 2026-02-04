FROM python:3.11-slim

WORKDIR /app

# Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libjpeg62-turbo-dev zlib1g-dev \
  && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY src ./src
COPY weights ./weights

ENV MODEL_PATH=weights/best.pt
ENV DEVICE=auto
ENV FORCE_CPU=0
ENV MAX_FILES=16
ENV MAX_IMAGE_MB=8

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
