"""Layout-aware chunking: list[Element] -> list[Chunk].

Rules:
  * Tables are kept whole (never split) so structured reasoning stays intact.
  * Text/OCR/code elements are grouped by contiguous (page, type, section) runs
    and token-split with overlap — this keeps citations precise (a chunk never
    straddles a page boundary) and keeps related prose together.
  * Code uses a larger token target so functions aren't sliced mid-body.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from src.config import ChunkingSettings
from src.ingestion.models import Chunk, ChunkType, Element
from src.utils.tokens import split_by_tokens

_CODE_TARGET_TOKENS = 800


def _chunk_id(source_file: str, index: int, text: str) -> str:
    """Deterministic id so re-ingesting the same file is idempotent."""
    digest = hashlib.md5(f"{source_file}|{index}|{text[:64]}".encode()).hexdigest()[:12]
    return f"{Path(source_file).stem}-{index}-{digest}"


def _make_chunk(text: str, source_file: str, file_type: str, ctype: ChunkType,
                page: int | None, section: str | None, index: int,
                extra: dict[str, Any] | None = None) -> Chunk:
    meta = dict(extra or {})
    if ctype == ChunkType.CODE:
        meta.setdefault("language", file_type)
    if ctype == ChunkType.OCR:
        meta.setdefault("ocr", True)
    return Chunk(
        id=_chunk_id(source_file, index, text),
        text=text,
        source_file=source_file,
        file_type=file_type,
        type=ctype,
        page=page,
        section=section,
        meta=meta,
    )


def build_chunks(elements: list[Element], source_file: str, file_type: str,
                 cfg: ChunkingSettings) -> list[Chunk]:
    """Convert loader elements into indexable chunks."""
    chunks: list[Chunk] = []
    index = 0
    buffer: list[str] = []
    buffer_key: tuple[int | None, ChunkType, str | None] | None = None

    def flush() -> None:
        nonlocal index, buffer
        if not buffer or buffer_key is None:
            buffer = []
            return
        page, ctype, section = buffer_key
        joined = "\n\n".join(buffer).strip()
        target = _CODE_TARGET_TOKENS if ctype == ChunkType.CODE else cfg.target_tokens
        for piece in split_by_tokens(joined, target, cfg.overlap_tokens):
            chunks.append(_make_chunk(piece, source_file, file_type, ctype,
                                      page, section, index))
            index += 1
        buffer = []

    for el in elements:
        if el.type == ChunkType.TABLE and cfg.keep_tables_whole:
            flush()
            buffer_key = None
            if el.text.strip():
                chunks.append(_make_chunk(el.text, source_file, file_type, el.type,
                                          el.page, el.section, index, extra=el.meta))
                index += 1
            continue

        key = (el.page, el.type, el.section)
        if buffer_key is None:
            buffer_key = key
        elif key != buffer_key:
            flush()
            buffer_key = key
        buffer.append(el.text)

    flush()
    return chunks
