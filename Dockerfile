# courtside-signals web app. The database stays outside the image, in
# /app/data: compose mounts ./data there, and a host without a disk downloads it
# from COURTSIDE_DB_URL at startup (docs/DEPLOY.md).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=2 COURTSIDE_DB=/app/data/courtside.db
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Done now so a site waking up doesn't have to: compile the code, and fetch the
# team logos (a build without them still works; the server gets them later).
RUN python -m compileall -q . && (python -c "from engine import schedule; schedule.logos()" || true)

EXPOSE 8000
# hosts such as Render choose the port
CMD ["sh", "-c", "exec python server.py --host 0.0.0.0 --port ${PORT:-8000}"]
