"""Embed the question and fetch the top-k most similar chunks."""

from src.config import MIN_SCORE, TOP_K
from src.embeddings import Embedder
from src.vectorstore import VectorStore


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder, min_score: float = MIN_SCORE):
        self.store = store
        self.embedder = embedder
        self.min_score = min_score

    def retrieve(self, question: str, k: int = TOP_K, course: str | None = None,
                 min_score: float | None = None) -> list[dict]:
        """Return up to k chunks (text, metadata, score), best first.

        course=None searches all courses. Chunks scoring below min_score are dropped.
        """
        threshold = self.min_score if min_score is None else min_score
        query_vector = self.embedder.embed_query(question)
        hits = self.store.query(query_vector, k=k, course=course)
        return [h for h in hits if h["score"] >= threshold]
