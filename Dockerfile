# syntax=docker/dockerfile:1

FROM python:3.11-slim

WORKDIR /app

ENV PYTHONPATH=/app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install CPU-only PyTorch
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install \
    --timeout 120 \
    --retries 10 \
    torch==2.14.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Install application dependencies
COPY requirements-deploy.txt .

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install \
    --timeout 120 \
    --retries 10 \
    -r requirements-deploy.txt \
    && python -m pip check

# Copy application files
COPY . .

# Create vector database storage directory
RUN mkdir -p /app/storage/chroma_db

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--server.fileWatcherType=none"]