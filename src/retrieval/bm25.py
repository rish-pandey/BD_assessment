"""In-memory BM25 sparse index for keyword/exact-term matching.

Dense embeddings miss exact tokens (IDs, codes, rare terms); BM25 covers that
blind spot. The index is cheap to rebuild, so it's reconstructed from the vector
store's full corpus whenever documents are added — the store stays the single
source of truth.
"""

from __future__ import annotations

import re

from src.ingestion.models import Chunk

_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """BM25Okapi over chunk texts, keyed by chunk id."""

    def __init__(self) -> None:
        self._ids: list[str] = []
        self._chunks: dict[str, Chunk] = {}
        self._bm25 = None

    def build(self, chunks: list[Chunk]) -> None:
        """(Re)build the index from a list of chunks."""
        from rank_bm25 import BM25Okapi

        self._chunks = {c.id: c for c in chunks}
        self._ids = [c.id for c in chunks]
        corpus = [_tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def query(self, text: str, k: int) -> list[tuple[str, float]]:
        """Top-k chunk ids by BM25 score (positive scores only)."""
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(text))
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(self._ids[i], float(s)) for i, s in ranked[:k] if s > 0]

    def get(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)

    def __len__(self) -> int:
        return len(self._ids)
