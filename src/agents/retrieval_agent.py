"""Retrieval agent: hybrid-search the store and assemble grounded context.

Produces a numbered, ``[n]``-marked context block plus a parallel citation list
so the synthesis agent can cite claims and the UI can render sources. On a retry
pass (``retries`` > 0) the search is broadened.
"""

from __future__ import annotations

from src.config import get_settings
from src.graph.state import GraphState
from src.retrieval.hybrid import ScoredChunk, get_retriever


def assemble_context(hits: list[ScoredChunk]) -> tuple[str, list[dict]]:
    """Turn ranked hits into an [n]-marked context string + citation records."""
    blocks: list[str] = []
    citations: list[dict] = []
    for i, sc in enumerate(hits, start=1):
        c = sc.chunk
        blocks.append(f"[{i}] (source: {c.location})\n{c.text}")
        citations.append({
            "marker": i,
            "location": c.location,
            "source_file": c.source_file,
            "page": c.page,
            "section": c.section,
            "type": c.type.value,
            "score": round(float(sc.score), 3),
        })
    return "\n\n".join(blocks), citations


def retrieve_node(state: GraphState) -> dict:
    cfg = get_settings().retrieval
    retries = state.get("retries", 0)
    k = cfg.final_k * (2 if retries else 1)  # broaden on retry

    hits = get_retriever().search(
        state["question"], k=k, file_names=state.get("file_names")
    )
    context, citations = assemble_context(hits)
    note = f"retrieval -> {len(hits)} chunks (k={k}{', retry' if retries else ''})"
    return {"retrieved": hits, "context": context, "citations": citations, "trace": [note]}
