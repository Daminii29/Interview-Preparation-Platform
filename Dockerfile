FROM python:3.12-slim

WORKDIR /app

# OpenCV system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn>=22.0.0

COPY . .

ENV HOST=0.0.0.0
ENV PORT=5050
EXPOSE 5050

CMD ["sh", "-c", "gunicorn prepvision_backend_standalone:app --bind 0.0.0.0:${PORT} --workers 2 --threads 4 --timeout 120"]
