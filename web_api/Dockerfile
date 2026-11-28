# CPU-only scale-to-zero Cloud Run orchestrator for lora-factory GitHub Pages studio.
# Built EXCLUSIVELY via Google Cloud Build (`gcloud builds submit`) -> Artifact Registry.
# Never run local `docker build` on amazonia-vm.

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

WORKDIR /app

COPY pyproject.toml GEMINI.md ./
COPY src/ ./src/
COPY specs/ ./specs/
COPY web_api/ ./web_api/

RUN python -m pip install --upgrade pip \
    && python -m pip install . "gunicorn>=23.0.0" "requests>=2.32.0" \
    && python -c "import web_api.app, lora_factory.apply, lora_factory.worker_apply; print('web-api build OK')"

EXPOSE 8080

CMD ["sh", "-c", "exec gunicorn --bind :${PORT:-8080} --workers 1 --threads 8 --timeout 180 web_api.app:application"]
