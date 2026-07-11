"""Ingestion entrypoint: file path(s) -> chunks (+ table sources, + errors).

    from src.ingestion.pipeline import ingest_file
    result = ingest_file("report.pdf")
    result.chunks     # list[Chunk] ready for embedding/indexing
    result.tables     # table sources the Table/Data agent can query with SQL
    result.error      # populated (instead of raising) if the file failed

Quick manual test:
    python -m src.ingestion.pipeline data/samples/sales.csv data/samples/report.md
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.config import get_settings
from src.ingestion.chunking import build_chunks
from src.ingestion.loaders import load_file
from src.ingestion.models import Chunk, ChunkType
from src.utils.logging import get_logger

log = get_logger("ingest")


@dataclass
class IngestResult:
    """Outcome of ingesting a single file."""

    source_file: str
    chunks: list[Chunk] = field(default_factory=list)
    tables: list[dict] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def ingest_file(path: str | Path) -> IngestResult:
    """Parse + chunk one file. Never raises — failures land in ``.error``."""
    p = Path(path)
    if not p.exists():
        return IngestResult(str(path), error="file not found")

    settings = get_settings()
    try:
        elements = load_file(p)
        file_type = p.suffix.lower().lstrip(".")
        chunks = build_chunks(elements, p.name, file_type, settings.chunking)

        # Collect table sources (with a real file path) for the SQL/data agent.
        tables = [
            {
                "chunk_id": c.id,
                "source_file": c.source_file,
                "path": c.meta.get("path"),
                "sheet": c.meta.get("sheet"),
                "columns": c.meta.get("columns", []),
                "n_rows": c.meta.get("n_rows"),
            }
            for c in chunks
            if c.type == ChunkType.TABLE and c.meta.get("kind") == "table_source"
        ]

        log.info("Ingested %s -> %d chunks (%d tables)", p.name, len(chunks), len(tables))
        return IngestResult(p.name, chunks=chunks, tables=tables)
    except Exception as err:  # noqa: BLE001 — surface, don't crash the batch
        log.error("Failed to ingest %s: %s", p.name, err)
        return IngestResult(p.name, error=str(err))


def ingest_paths(paths: list[str | Path]) -> list[IngestResult]:
    """Ingest many files, isolating failures per file."""
    return [ingest_file(p) for p in paths]


def _main() -> None:
    import sys

    if len(sys.argv) < 2:
        print("usage: python -m src.ingestion.pipeline <file> [<file> ...]")
        raise SystemExit(1)

    for res in ingest_paths(sys.argv[1:]):
        print(f"\n=== {res.source_file} ===")
        if not res.ok:
            print(f"  ERROR: {res.error}")
            continue
        print(f"  chunks: {len(res.chunks)} | table sources: {len(res.tables)}")
        by_type: dict[str, int] = {}
        for c in res.chunks:
            by_type[c.type.value] = by_type.get(c.type.value, 0) + 1
        print(f"  by type: {by_type}")
        for c in res.chunks[:3]:
            preview = c.text[:110].replace("\n", " ")
            print(f"    - [{c.type.value:5}] {c.location:28} :: {preview}...")


if __name__ == "__main__":
    _main()
