FROM python:3.12-slim

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.9.25 /uv /usr/local/bin/uv
COPY serving/pyproject.toml serving/uv.lock ./serving/
RUN uv sync --project ./serving --locked --no-dev

COPY src ./src

COPY model ./model
COPY reports/gate.json ./reports/gate.json

RUN python -c "import json; verdict=json.load(open('reports/gate.json', encoding='utf-8')); assert verdict.get('status') == 'pass', 'REFUSING to build: recorded quality gate is not GO'"

ENV MODEL_PATH=/app/model/model.pkl \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uv", "run", "--project", "/app/serving", "--locked", "--no-dev", "uvicorn", "mlops_project.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
