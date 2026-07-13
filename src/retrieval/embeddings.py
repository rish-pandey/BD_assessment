"""Sentence-embedding wrapper around a bge-small model.

bge models expect an instruction prefix on *queries* (not documents) for best
retrieval quality — that asymmetry is handled here so callers don't have to
think about it. Embeddings are L2-normalized so cosine similarity == dot product.
"""

from __future__ import annotations

from functools import lru_cache

from src.config import EmbeddingSettings, get_settings
from src.utils.logging import get_logger

log = get_logger("embeddings")


class Embedder:
    """Loads a SentenceTransformer once and embeds documents/queries."""

    def __init__(self, settings: EmbeddingSettings) -> None:
        from sentence_transformers import SentenceTransformer

        log.info("Loading embedding model '%s' (first run downloads it)...", settings.model)
        self.model = SentenceTransformer(settings.model, device="cpu")
        self.batch_size = settings.batch_size
        self.query_prefix = settings.query_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passage texts for indexing."""
        if not texts:
            return []
        vecs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query (with the retrieval instruction prefix)."""
        vec = self.model.encode(
            self.query_prefix + text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vec.tolist()

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Process-wide embedder singleton (model load is expensive)."""
    return Embedder(get_settings().embeddings)
