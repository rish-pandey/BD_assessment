"""Hybrid retriever: dense + sparse, fused with RRF, then cross-encoder reranked.

Pipeline for a query:
  1. dense  : embed query -> Chroma cosine top-k
  2. sparse : BM25 top-k (exact-term matching)
  3. fuse   : Reciprocal Rank Fusion (rank-based, no score calibration needed)
  4. rerank : cross-encoder re-scores the fused shortlist -> final_k

This is the single retrieval entrypoint used by the agents/UI.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.ingestion.models import Chunk
from src.retrieval.bm25 import BM25Index
from src.retrieval.embeddings import get_embedder
from src.retrieval.rerank import get_reranker
from src.retrieval.vectorstore import VectorStore
from src.utils.logging import get_logger

log = get_logger("hybrid")


class ScoredChunk(BaseModel):
    """A retrieved chunk plus its final score and provenance."""

    chunk: Chunk
    score: float
    retrievers: list[str] = Field(default_factory=list)  # {"dense","sparse"}


def _rrf(rank_lists: list[list[str]], k: int) -> dict[str, float]:
    """Reciprocal Rank Fusion over several ranked id-lists."""
    scores: dict[str, float] = defaultdict(float)
    for ids in rank_lists:
        for rank, cid in enumerate(ids):
            scores[cid] += 1.0 / (k + rank + 1)
    return scores


class HybridRetriever:
    """Owns the embedder, vector store, BM25 index, and reranker."""

    def __init__(self, settings: Settings) -> None:
        self.cfg = settings.retrieval
        self.embedder = get_embedder()
        self.store = VectorStore(settings.vectorstore)
        self.bm25 = BM25Index()
        self._reranker = None  # lazy: only load if enabled and something to search
        # Rebuild the sparse index from whatever is already persisted.
        self.bm25.build(self.store.get_all_chunks())

    # ------------------------------------------------------------------ #
    def add(self, chunks: list[Chunk]) -> int:
        """Embed + index chunks; rebuild the sparse index. Returns count added."""
        if not chunks:
            return 0
        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        self.store.add(chunks, embeddings)
        self.bm25.build(self.store.get_all_chunks())
        log.info("Indexed %d chunks (store total: %d)", len(chunks), self.store.count())
        return len(chunks)

    def search(self, query: str, k: int | None = None,
               file_names: list[str] | None = None) -> list[ScoredChunk]:
        """Hybrid search. ``file_names`` optionally restricts to those sources."""
        if self.store.count() == 0:
            return []
        final_k = k or self.cfg.final_k

        dense = self.store.query(self.embedder.embed_query(query), self.cfg.top_k_dense)
        sparse = self.bm25.query(query, self.cfg.top_k_sparse)

        # Assemble the candidate pool and remember who found each chunk.
        pool: dict[str, Chunk] = {c.id: c for c, _ in dense}
        found_by: dict[str, set[str]] = defaultdict(set)
        for c, _ in dense:
            found_by[c.id].add("dense")
        for cid, _ in sparse:
            found_by[cid].add("sparse")
            if cid not in pool and (c := self.bm25.get(cid)):
                pool[cid] = c

        if file_names:
            allow = set(file_names)
            pool = {cid: c for cid, c in pool.items() if c.source_file in allow}
        if not pool:
            return []

        fused = _rrf([[c.id for c, _ in dense], [cid for cid, _ in sparse]], self.cfg.rrf_k)
        ordered = sorted(pool.values(), key=lambda c: fused.get(c.id, 0.0), reverse=True)

        # Rerank the shortlist when enabled; otherwise return fused ordering.
        if self.cfg.rerank.enabled:
            candidates = ordered[: self.cfg.rerank.candidates]
            reranked = self._get_reranker().rerank(query, candidates, final_k)
            return [
                ScoredChunk(chunk=c, score=s, retrievers=sorted(found_by[c.id]))
                for c, s in reranked
            ]
        return [
            ScoredChunk(chunk=c, score=fused.get(c.id, 0.0), retrievers=sorted(found_by[c.id]))
            for c in ordered[:final_k]
        ]

    def _get_reranker(self):
        if self._reranker is None:
            self._reranker = get_reranker()
        return self._reranker

    def count(self) -> int:
        return self.store.count()

    def reset(self) -> None:
        self.store.reset()
        self.bm25 = BM25Index()


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    """Process-wide retriever singleton."""
    return HybridRetriever(get_settings())


def _main() -> None:
    """Index the bundled samples and run a few demo queries."""
    import glob

    from src.ingestion.pipeline import ingest_paths

    retriever = get_retriever()
    results = ingest_paths(sorted(glob.glob("data/samples/*")))
    chunks = [c for res in results for c in res.chunks]
    retriever.add(chunks)
    print(f"\nindexed {len(chunks)} chunks; store total = {retriever.count()}\n")

    for q in [
        "Which region underperformed?",
        "how much did revenue grow in Q2",
        "fibonacci function",
    ]:
        print(f"Q: {q}")
        for sc in retriever.search(q):
            preview = sc.chunk.text[:75].replace("\n", " ")
            src = "+".join(sc.retrievers)
            print(f"   {sc.score:7.3f} [{src:12}] {sc.chunk.location:26} {preview}")
        print()


if __name__ == "__main__":
    _main()
