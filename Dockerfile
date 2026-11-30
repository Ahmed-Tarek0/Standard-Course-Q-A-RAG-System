# Alternative deployment: a self-contained container with the app and a prebuilt index.
#   docker build -t course-rag .
#   docker run -p 8501:8501 -e GEMINI_API_KEY=your-key course-rag
FROM python:3.12-slim

ENV PYTHONUTF8=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    LLM_FALLBACKS=ollama \
    OLLAMA_URL=http://host.docker.internal:11434

WORKDIR /app

# Install the CPU-only build of PyTorch first (much smaller than the CUDA build).
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Download the embedding model and build the vector index at build time,
# so the container starts quickly. The API key is NOT needed for this step.
RUN python -m src.ingest

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
