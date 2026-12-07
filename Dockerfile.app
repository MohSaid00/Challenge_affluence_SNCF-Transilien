FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir pandas numpy streamlit plotly
COPY src ./src
COPY app ./app
ENV PYTHONPATH=/app/src
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]