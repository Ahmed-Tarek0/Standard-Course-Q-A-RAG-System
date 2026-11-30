"""
Uploaded files: a small in-memory knowledge base for one browser session.

Uploads go through the same loaders, cleaning, chunking and embeddings as the
course files, but their chunks are kept in a numpy matrix in memory only. They
are never written to data/ or chroma_db/ and never mixed with the courses.
"""

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from src import config
from src.chunking import chunk_documents
from src.cleaning import clean_documents
from src.loaders import load_bytes


class InMemoryStore:
    """Has the same query() method as VectorStore, so the normal Retriever can use it."""

    def __init__(self):
        self.texts: list[str] = []
        self.metadatas: list[dict] = []
        self.embeddings = np.zeros((0, 0), dtype=np.float32)
        self.files: dict[str, dict] = {}     # sha1 of the file -> {"name", "chunks"}
        self.rejected: dict[str, str] = {}   # sha1 of the file -> reason it was skipped

    def count(self) -> int:
        return len(self.texts)

    def add(self, chunks, embeddings):
        vectors = np.asarray(embeddings, dtype=np.float32)
        self.embeddings = vectors if self.count() == 0 else np.vstack([self.embeddings, vectors])
        self.texts.extend(c.text for c in chunks)
        self.metadatas.extend(dict(c.metadata) for c in chunks)

    def query(self, query_embedding, k: int = 4, course: str | None = None) -> list[dict]:
        if self.count() == 0:
            return []
        # Vectors are normalized, so the dot product is the cosine similarity.
        scores = self.embeddings @ np.asarray(query_embedding, dtype=np.float32)
        best = np.argsort(-scores)[:k]
        return [{"text": self.texts[i], "metadata": self.metadatas[i],
                 "score": round(float(scores[i]), 4)} for i in best]

    def stats(self) -> dict:
        return {
            "total_files": len(self.files),
            "total_chunks": self.count(),
            "files": [(f["name"], f["chunks"]) for f in self.files.values()],
            "file_types": dict(Counter(Path(f["name"]).suffix.lstrip(".") for f in self.files.values())),
        }


def _read_upload(name: str, data: bytes, store: InMemoryStore, embedder):
    """Process one file. Returns None on success or the reason it was skipped."""
    suffix = Path(name).suffix.lower()
    if suffix not in config.SUPPORTED_EXTENSIONS:
        return "unsupported file type (use PDF, DOCX, TXT or CSV)."
    if len(store.files) >= config.MAX_UPLOAD_FILES:
        return f"skipped, you can upload at most {config.MAX_UPLOAD_FILES} files per session."
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        return f"skipped, the file is larger than {config.MAX_UPLOAD_MB} MB."
    if not data.strip():
        return "the file is empty."
    try:
        docs = load_bytes(data, name, config.UPLOAD_COURSE)
    except ValueError as error:
        if "password" in str(error):
            return "the PDF is password protected."
        return f"the file could not be read ({error})."
    except Exception:  # noqa: BLE001 - any parser error means a damaged file
        return "the file could not be read. It may be damaged or not a real " + suffix.lstrip(".").upper() + " file."

    chunks = chunk_documents(clean_documents(docs))
    if not chunks:
        return "no text found in the file. Scanned PDFs (images of text) are not supported."
    if store.count() + len(chunks) > config.MAX_UPLOAD_CHUNKS:
        return (f"skipped, it would go over the limit of {config.MAX_UPLOAD_CHUNKS} chunks "
                f"for uploaded files ({len(chunks)} chunks, {store.count()} already used).")

    store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    return None


def process_uploads(files, store: InMemoryStore, embedder) -> list[str]:
    """Add new uploaded files to the store and return a message for each skipped file.

    `files` are Streamlit UploadedFile objects (anything with .name and .getvalue()).
    A file that was already processed in this session is not embedded again.
    """
    messages = []
    for file in files:
        data = file.getvalue()
        digest = hashlib.sha1(data).hexdigest()
        if digest in store.files:
            continue
        if digest not in store.rejected:
            before = store.count()
            reason = _read_upload(file.name, data, store, embedder)
            if reason is None:
                store.files[digest] = {"name": file.name, "chunks": store.count() - before}
                continue
            store.rejected[digest] = reason
        messages.append(f"{file.name}: {store.rejected[digest]}")
    return messages
