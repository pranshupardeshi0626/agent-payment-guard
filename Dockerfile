# Agent Payment Guard — single slim Python image shared by FastAPI and Streamlit.
FROM python:3.12-slim

# Keep Python logs instant and avoid writing .pyc files inside the container.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONPATH=/app

WORKDIR /app

# Install CPU-only PyTorch first so the image stays compact (skips multi-GB CUDA libs).
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

# Copy dependency list first so Docker caches this slow layer between code edits.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Pre-download the local embedding model into the image so runtime works offline.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy project files (.env and caches are excluded by .dockerignore).
COPY pyproject.toml README.md run.py ./
COPY .streamlit ./.streamlit
COPY docs ./docs
COPY data ./data
COPY eval ./eval
COPY src ./src
COPY tests ./tests

# Build the local Chroma vector index inside the image.
RUN python -m src.rag

EXPOSE 8000 8501

# Default command runs FastAPI; docker-compose overrides this for the Streamlit service.
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

