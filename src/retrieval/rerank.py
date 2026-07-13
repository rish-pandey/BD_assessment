"""Cross-encoder reranker.

The fused candidate list is re-scored by a cross-encoder that reads the query
and each passage *together* — far more accurate than the bi-encoder similarity
used for first-stage retrieval, at the cost of running one model pass per
candidate (hence we only rerank a small shortlist).
"""

from __future__ import annotations

from functools import lru_cache

from src.config import RerankSettings, get_settings
from src.ingestion.models import Chunk
from src.utils.logging import get_logger

log = get_logger("rerank")


class Reranker:
    """Wraps a SentenceTransformers CrossEncoder."""

    def __init__(self, settings: RerankSettings) -> None:
        from sentence_transformers import CrossEncoder

        log.info("Loading reranker '%s'...", settings.model)
        self.model = CrossEncoder(settings.model, device="cpu")

    def rerank(self, query: str, chunks: list[Chunk], top_k: int) -> list[tuple[Chunk, float]]:
        """Return the top_k chunks by cross-encoder relevance (best first)."""
        if not chunks:
            return []
        pairs = [(query, c.text) for c in chunks]
        scores = self.model.predict(pairs, show_progress_bar=False)
        ranked = sorted(zip(chunks, scores), key=lambda x: float(x[1]), reverse=True)
        return [(c, float(s)) for c, s in ranked[:top_k]]


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    """Process-wide reranker singleton."""
    return Reranker(get_settings().retrieval.rerank)
