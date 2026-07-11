"""Normalized data model shared across the ingestion pipeline.

Loaders emit :class:`Element` objects (a unit of content + where it came from).
The chunker turns elements into :class:`Chunk` objects (embedding/retrieval
units that carry citation metadata: file, page, section, type).
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ChunkType(str, Enum):
    """What kind of content a chunk holds — drives agent routing later."""

    TEXT = "text"      # prose from documents
    TABLE = "table"    # spreadsheet / extracted table (kept whole)
    CODE = "code"      # source code files
    OCR = "ocr"        # text recovered from images / scanned pages


class Element(BaseModel):
    """A raw unit of content produced by a loader, before chunking."""

    text: str
    type: ChunkType = ChunkType.TEXT
    page: int | None = None            # 1-based page/slide number, if meaningful
    section: str | None = None         # nearest heading / sheet / table name
    meta: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """An indexable, citable unit of content."""

    id: str
    text: str
    source_file: str
    file_type: str                     # extension without the dot, e.g. "pdf"
    type: ChunkType = ChunkType.TEXT
    page: int | None = None
    section: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)

    @property
    def location(self) -> str:
        """Human-readable citation label, e.g. ``report.pdf (p.3)``."""
        if self.page is not None:
            return f"{self.source_file} (p.{self.page})"
        if self.section:
            return f"{self.source_file} [{self.section}]"
        return self.source_file
