"""
Build the index: load -> clean -> chunk -> embed -> store.

    python -m src.ingest            # build only if something changed
    python -m src.ingest --rebuild  # force a full rebuild
"""

import argparse
import time

from src.chunking import chunk_documents
from src.cleaning import clean_documents
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR, EMBEDDING_MODEL
from src.embeddings import Embedder
from src.loaders import list_course_files, load_all_documents
from src.vectorstore import VectorStore, make_fingerprint

# Bump this when the loading, cleaning or chunking code changes to force a rebuild.
PIPELINE_VERSION = 2


def build_index(store: VectorStore, embedder: Embedder, data_dir=DATA_DIR,
                chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP,
                force: bool = False, verbose: bool = True) -> dict:
    """Build the index if the data or settings changed and return a summary."""
    files = [path for _, path in list_course_files(data_dir)]
    settings = {"chunk_size": chunk_size, "overlap": overlap, "model": embedder.model_name,
                "pipeline_version": PIPELINE_VERSION}
    fingerprint = make_fingerprint(files, settings)

    if not force and store.count() > 0 and store.fingerprint() == fingerprint:
        if verbose:
            print(f"Index is up to date ({store.count()} chunks). Nothing to do.")
        return {"skipped": True, "chunks": store.count()}

    start = time.time()
    docs = load_all_documents(data_dir)
    cleaned = clean_documents(docs)
    chunks = chunk_documents(cleaned, chunk_size, overlap)
    embeddings = embedder.embed_documents([c.text for c in chunks])

    store.reset(fingerprint)
    store.add_chunks(chunks, embeddings)

    summary = {"skipped": False, "files": len(files), "documents": len(docs),
               "cleaned_documents": len(cleaned), "chunks": store.count(),
               "seconds": round(time.time() - start, 1)}
    if verbose:
        print(f"Indexed {summary['files']} files -> {summary['documents']} documents -> "
              f"{summary['chunks']} chunks in {summary['seconds']} s.")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the course knowledge base.")
    parser.add_argument("--rebuild", action="store_true", help="force a full rebuild")
    args = parser.parse_args()
    build_index(VectorStore(), Embedder(EMBEDDING_MODEL), force=args.rebuild)
