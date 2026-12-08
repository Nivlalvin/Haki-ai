FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY hakiflow_ai ./hakiflow_ai
RUN pip install --no-cache-dir . && useradd --system --uid 10001 app
USER app
EXPOSE 8090
CMD ["uvicorn", "hakiflow_ai.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8090"]
