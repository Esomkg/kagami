# ECR Public mirror of the Docker official image: no Docker Hub pull limits in CI.
ARG BASE_IMAGE=public.ecr.aws/docker/library/python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /app

# LightGBM needs OpenMP at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-serve.txt ./
RUN pip install --no-cache-dir -r requirements-serve.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Bake the SigLIP weights into the image so tasks start without reaching Hugging Face.
ARG EMBED_MODEL=google/siglip-base-patch16-224
RUN python -c "from transformers import AutoModel, AutoProcessor as P; m='${EMBED_MODEL}'; AutoModel.from_pretrained(m); P.from_pretrained(m)"
ENV HF_HUB_OFFLINE=1

COPY kagami ./kagami
COPY feature_repo ./feature_repo
# Serving artefacts from the DVC pipeline (`dvc pull` them first): catalogue, scene index, recommenders.
COPY data/processed/anime.parquet ./data/processed/
COPY data/index ./data/index
COPY data/models ./data/models
COPY data/features/content ./data/features/content

RUN useradd --create-home app && chown -R app /app /opt/hf
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "kagami.api:app", "--host", "0.0.0.0", "--port", "8000"]
