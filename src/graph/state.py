"""Shared state for the LangGraph multi-agent pipeline.

Nodes return partial dicts that LangGraph merges into this state. ``trace`` uses
an additive reducer so every node can append a reasoning line (transparency),
while single-writer fields (context, answer, ...) use last-write-wins.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, TypedDict


class GraphState(TypedDict, total=False):
    # --- inputs ---
    question: str
    history: list[dict]                 # prior turns: [{"role","content"}, ...]
    file_names: Optional[list[str]]     # optional retrieval scope

    # --- routing ---
    route: str                          # "retrieval" | "table" | "smalltalk"

    # --- evidence ---
    retrieved: list[Any]                # list[ScoredChunk]
    context: str                        # assembled, [n]-marked context
    citations: list[dict]               # [{marker, location, source_file, page}]
    table_result: Optional[dict]        # {sql, columns, rows, error, ...}

    # --- answer + verification ---
    answer: str
    confidence: float
    grounded: bool
    verified: bool
    retries: int

    # --- transparency ---
    trace: Annotated[list[str], operator.add]
