# courtside-signals web app. The database stays outside the image, in
# /app/data: compose mounts ./data there, and a host without a disk downloads it
# from COURTSIDE_DB_URL at startup (docs/DEPLOY.md).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=2 COURTSIDE_DB=/app/data/courtside.db
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
# hosts such as Render choose the port
CMD ["sh", "-c", "exec python server.py --host 0.0.0.0 --port ${PORT:-8000}"]
