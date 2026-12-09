# Imagen para Hugging Face Spaces (SDK "docker"). También sirve en Render, Railway, Fly.io, etc.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# HF Spaces ejecuta el contenedor con el usuario 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=user . .

# Descarga el dataset y genera los artefactos durante el build (≈2 min),
# así el servidor arranca en segundos. MAX_JOBS limita el tamaño en hosts con poca RAM.
ARG MAX_JOBS=
RUN python build_artifacts.py ${MAX_JOBS:+--max-jobs $MAX_JOBS} \
    && rm -rf artifacts/.cache \
    && mkdir -p data && chown -R user:user /home/user/app

USER user
# Si el Space tiene almacenamiento persistente, define DATA_DIR=/data para conservar los usuarios
ENV DATA_DIR=/home/user/app/data PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
