FROM python:3.13-slim

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_SYSTEM_PYTHON=1

COPY pyproject.toml uv.lock ./

RUN uv sync --frozen --no-dev --no-cache

COPY src/ ./src/
COPY models/ ./models/

EXPOSE 8000

# Health check - verify the service is responding
# Checks the root endpoint every 30 seconds
# Starts after 5 seconds, with 3 retries before marking unhealthy
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/').read()" || exit 1

CMD ["uv", "run", "uvicorn", "src.predict.predict:app", "--host", "0.0.0.0", "--port", "8000"]
