"""
Persistent ChromaDB collection in chroma_db/, one collection for all courses.

The course is stored in each chunk's metadata so the retriever can filter on it.
Indexing is idempotent: chunk ids are content hashes (upsert never duplicates),
and a fingerprint of the data and settings is saved so an unchanged index is
not rebuilt.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import chromadb
from chromadb.config import Settings

from src.config import CHROMA_DIR, COLLECTION_NAME
from src.loaders import Document


def chunk_id(doc: Document) -> str:
    m = doc.metadata
    key = "|".join(str(m.get(k, "")) for k in
                   ("course", "file_name", "page", "row", "section", "chunk_index"))
    return hashlib.sha1((key + "|" + doc.text).encode("utf-8")).hexdigest()


def _clean_metadata(meta: dict) -> dict:
    """Chroma metadata only accepts str, int, float and bool."""
    return {k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool))}


class VectorStore:
    def __init__(self, persist_dir: Path = CHROMA_DIR, collection_name: str = COLLECTION_NAME):
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir), settings=Settings(anonymized_telemetry=False))
        self.collection = self._get_collection()

    def _get_collection(self):
        # We pass our own embeddings, so Chroma needs no embedding function.
        return self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )

    def fingerprint(self) -> str:
        return (self.collection.metadata or {}).get("fingerprint", "")

    def reset(self, fingerprint: str = ""):
        """Replace the collection with an empty one."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name, embedding_function=None,
            metadata={"hnsw:space": "cosine", "fingerprint": fingerprint})

    def add_chunks(self, chunks: list[Document], embeddings, batch_size: int = 256):
        ids = [chunk_id(c) for c in chunks]
        for start in range(0, len(chunks), batch_size):
            end = start + batch_size
            self.collection.upsert(
                ids=ids[start:end],
                documents=[c.text for c in chunks[start:end]],
                metadatas=[_clean_metadata(c.metadata) for c in chunks[start:end]],
                embeddings=[list(map(float, e)) for e in embeddings[start:end]],
            )

    def count(self) -> int:
        return self.collection.count()

    def query(self, query_embedding, k: int = 4, course: str | None = None) -> list[dict]:
        """Return the k nearest chunks as dicts with text, metadata and score."""
        if self.count() == 0:
            return []
        where = {"course": course} if course else None
        result = self.collection.query(
            query_embeddings=[list(map(float, query_embedding))],
            n_results=min(k, self.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for text, meta, dist in zip(result["documents"][0], result["metadatas"][0],
                                    result["distances"][0]):
            # Chroma returns cosine distance, so similarity = 1 - distance.
            hits.append({"text": text, "metadata": meta, "score": round(1.0 - dist, 4)})
        return hits

    def stats(self) -> dict:
        """Counts of files, chunks and file types for the sidebar and notebook."""
        metas = self.collection.get(include=["metadatas"])["metadatas"] if self.count() else []
        files = {(m["course"], m["file_name"]) for m in metas}
        return {
            "total_chunks": len(metas),
            "total_files": len(files),
            "chunks_per_course": dict(Counter(m["course"] for m in metas)),
            "files_per_course": dict(Counter(c for c, _ in files)),
            "file_types": dict(Counter(Path(f).suffix.lstrip(".") for _, f in files)),
        }


def make_fingerprint(files: list[Path], settings: dict) -> str:
    """Hash of the data files and the indexing settings."""
    h = hashlib.sha1(json.dumps(settings, sort_keys=True).encode("utf-8"))
    for path in sorted(files):
        h.update(path.name.encode("utf-8"))
        h.update(path.read_bytes())
    return h.hexdigest()
