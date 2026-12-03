FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=7860 RAG_DATA_DIR=/app/data/workspace MODEL_DEVICE=cpu
WORKDIR /app
RUN useradd -m -u 1000 appuser
COPY requirements.txt .
ARG WITH_MCP=false
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch && pip install -r requirements.txt \n    && if [ "$WITH_MCP" = "true" ]; then pip install mcp==1.30.0; fi
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser web ./web
RUN mkdir -p /app/data/workspace && chown -R appuser:appuser /app/data
USER appuser
EXPOSE 7860
CMD ["sh", "-c", "uvicorn src.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --no-proxy-headers"]
