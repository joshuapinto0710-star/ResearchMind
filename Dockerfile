FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    API_HOST=0.0.0.0 \
    CHROMA_PERSIST_DIRECTORY=/app/data/vector_store \
    DOCUMENT_STORAGE_DIRECTORY=/app/data/documents

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN python -m pip install -r requirements.txt \
    && groupadd --system researchmind \
    && useradd --system --gid researchmind --home-dir /app researchmind \
    && mkdir -p /app/data/vector_store /app/data/documents \
    && chown -R researchmind:researchmind /app

COPY --chown=researchmind:researchmind api ./api
COPY --chown=researchmind:researchmind app ./app
COPY --chown=researchmind:researchmind src ./src

USER researchmind

EXPOSE 8000 8501

CMD ["python", "-m", "api"]
