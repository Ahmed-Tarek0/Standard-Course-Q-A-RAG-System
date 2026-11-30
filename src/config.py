"""
Project settings. Every value can be overridden with an environment variable
or a local .env file. Paths are relative to the project root.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

def get_setting(name: str, default: str | None = None) -> str | None:
    """Read a setting from Streamlit secrets first, then from the environment.

    The environment already contains the values from .env, because load_dotenv
    never overrides variables that are set.
    """
    try:
        import streamlit as st
        # st.secrets raises if no secrets file exists, so check first.
        if st.secrets.load_if_toml_exists() and name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)


# Hide progress bars and telemetry.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# Paths
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

# Folder name -> display name
COURSES = {
    "machine_learning": "Machine Learning",
    "python_programming": "Python Programming",
    "databases_sql": "Databases & SQL",
}
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv"}

# Uploaded files form a separate, in-memory course for one browser session.
UPLOAD_COURSE = "my_files"
UPLOAD_COURSE_NAME = "My files"
MAX_UPLOAD_FILES = 5
MAX_UPLOAD_MB = 5
MAX_UPLOAD_CHUNKS = 300

# Chunking (sizes in characters)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Embeddings and vector store
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "course_materials")

# Retrieval
TOP_K = int(os.getenv("TOP_K", "4"))
# Chunks with a lower cosine similarity are dropped.
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.60"))

# LLM
LLM_PROVIDER = get_setting("LLM_PROVIDER", "gemini").lower()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
# Used when the main Gemini model is busy or unavailable.
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
HF_MODEL = os.getenv("HF_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
# Providers to try, in order, if the main one fails.
LLM_FALLBACKS = [p.strip().lower() for p in
                 get_setting("LLM_FALLBACKS", "ollama,huggingface").split(",") if p.strip()]
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))

NOT_FOUND_MESSAGE = "I could not find this in the course materials."
NOT_CONFIGURED_MESSAGE = "The demo is not configured correctly. Please contact the owner."
QUOTA_MESSAGE = "The demo has reached its daily limit, please try again tomorrow."
UNAVAILABLE_MESSAGE = "The language model is not available right now. Please try again in a minute."


def course_name(key: str | None) -> str | None:
    """Display name of a course key, including the uploaded files."""
    if key == UPLOAD_COURSE:
        return UPLOAD_COURSE_NAME
    return COURSES.get(key, key)


def running_on_streamlit_cloud():
    """Streamlit Community Cloud mounts the repository under /mount/src."""
    return Path.cwd().as_posix().startswith("/mount/src")


def get_gemini_api_key():
    """Gemini key from Streamlit secrets, the environment or .env (None if missing)."""
    return get_setting("GEMINI_API_KEY") or None
