FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir pandas numpy fastapi "uvicorn[standard]"
COPY src ./src
COPY api ./api
ENV PYTHONPATH=/app/src:/app/api
EXPOSE 8000
HEALTHCHECK --interval=30s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]