FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LIVESCRIBE_HOST=0.0.0.0 \
    LIVESCRIBE_PORT=8765 \
    LIVESCRIBE_DATA_DIR=/data \
    LIVESCRIBE_BUFFER_DIR=/dev/shm/livescribe_buffer

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY livescribe ./livescribe

RUN pip install --no-cache-dir --no-deps . \
    && mkdir -p /data /dev/shm/livescribe_buffer

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=3)"

ENTRYPOINT ["livescribe"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8765"]
