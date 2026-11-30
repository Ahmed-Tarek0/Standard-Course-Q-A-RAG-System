"""
Local sentence-transformers embeddings (default: BAAI/bge-small-en-v1.5, 384 dims).

BGE works best when search queries get an instruction prefix, so queries and
documents are embedded with separate methods.
"""

import random

import numpy as np

from src.config import EMBEDDING_MODEL

random.seed(42)
np.random.seed(42)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_name: str = EMBEDDING_MODEL, device: str = "cpu"):
        # Slow import, so only load it when needed.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.dimension = self.model.get_embedding_dimension()

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed chunks. Vectors are normalized, so cosine similarity = dot product."""
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a question, adding the BGE prefix when needed."""
        if "bge" in self.model_name.lower():
            query = BGE_QUERY_PREFIX + query
        return self.model.encode([query], normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True)[0]
