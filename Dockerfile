FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app PATH="/app/.venv/bin:$PATH"
RUN pip install --no-cache-dir uv==0.13.9
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-default-groups --group web --group ml
RUN useradd --create-home --uid 10001 inspection
COPY --chown=inspection:inspection . .
RUN uv sync --locked --no-default-groups --group web --group ml
RUN apt-get update && apt-get upgrade -y --no-install-recommends && rm -rf /var/lib/apt/lists/*
USER inspection
EXPOSE 8000
ENTRYPOINT ["sh", "/app/scripts/container-entrypoint.sh"]
CMD ["python", "-m", "uvicorn", "visual_inspection.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
