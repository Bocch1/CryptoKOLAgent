ARG CKA_PYTHON_BASE_IMAGE=python:3.14-slim
FROM ${CKA_PYTHON_BASE_IMAGE}
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CKA_RESEARCH_DB=/state/replays.sqlite3 \
    CKA_DATA_DIR=/market-data \
    CKA_LIVE_CACHE_DIR=/state/market-cache
WORKDIR /app
COPY deploy/research.requirements.txt /tmp/research.requirements.txt
RUN pip install --no-cache-dir -r /tmp/research.requirements.txt \
    && groupadd --gid 10001 cka \
    && useradd --uid 10001 --gid 10001 --no-create-home cka \
    && mkdir /state /market-data \
    && touch /state/.keep \
    && chown -R 10001:10001 /state
COPY src/ /app/src/
USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "cryptokolagent.interfaces.research_web.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers"]
