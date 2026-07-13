"""Chroma-backed dense vector store.

Persists chunks (text + citation metadata + embedding) and does cosine
nearest-neighbour search. Chroma metadata must be flat scalars, so a chunk's
free-form ``meta`` dict is stored as a JSON string and rebuilt on read.
"""

from __future__ import annotations

import json

from src.config import VectorStoreSettings, get_settings
from src.ingestion.models import Chunk, ChunkType
from src.utils.logging import get_logger

log = get_logger("vectorstore")


def _to_metadata(chunk: Chunk) -> dict:
    """Flatten a chunk's metadata into Chroma-safe scalars."""
    md: dict = {
        "source_file": chunk.source_file,
        "file_type": chunk.file_type,
        "ctype": chunk.type.value,
        "meta_json": json.dumps(chunk.meta, default=str),
    }
    if chunk.page is not None:
        md["page"] = int(chunk.page)
    if chunk.section:
        md["section"] = chunk.section
    return md


def _from_record(cid: str, document: str, md: dict) -> Chunk:
    """Rebuild a Chunk from a stored Chroma record."""
    return Chunk(
        id=cid,
        text=document or "",
        source_file=md.get("source_file", ""),
        file_type=md.get("file_type", ""),
        type=ChunkType(md.get("ctype", "text")),
        page=md.get("page"),
        section=md.get("section"),
        meta=json.loads(md.get("meta_json", "{}")),
    )


class VectorStore:
    """Thin wrapper over a persistent Chroma collection."""

    def __init__(self, settings: VectorStoreSettings) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        persist_dir = str(get_settings().abspath(settings.persist_dir))
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            settings.collection,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Upsert chunks + embeddings (idempotent on chunk id)."""
        if not chunks:
            return
        self.collection.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[_to_metadata(c) for c in chunks],
            embeddings=embeddings,
        )

    def query(self, query_embedding: list[float], k: int) -> list[tuple[Chunk, float]]:
        """Cosine nearest neighbours -> [(chunk, similarity)] (best first)."""
        if self.count() == 0:
            return []
        res = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        out: list[tuple[Chunk, float]] = []
        for cid, doc, md, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            out.append((_from_record(cid, doc, md), 1.0 - float(dist)))  # cosine sim
        return out

    def get_all_chunks(self) -> list[Chunk]:
        """Return every stored chunk (used to (re)build the BM25 index)."""
        if self.count() == 0:
            return []
        res = self.collection.get(include=["documents", "metadatas"])
        return [
            _from_record(cid, doc, md)
            for cid, doc, md in zip(res["ids"], res["documents"], res["metadatas"])
        ]

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        """Drop and recreate the collection (fresh index)."""
        name = self.collection.name
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(
            name, metadata={"hnsw:space": "cosine"}
        )
        log.info("Reset collection '%s'", name)
