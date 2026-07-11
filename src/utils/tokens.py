"""Token counting and token-based text splitting.

Uses tiktoken's ``cl100k_base`` as a model-agnostic tokenizer. We only need it
for *sizing* chunks consistently, so the exact tokenizer of the target model
doesn't matter — this keeps chunking deterministic and dependency-light.
"""

from __future__ import annotations

import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Number of tokens in ``text``."""
    return len(_ENC.encode(text or ""))


def split_by_tokens(text: str, target: int, overlap: int) -> list[str]:
    """Split ``text`` into ~``target``-token windows with ``overlap`` carry-over.

    Returns an empty list for blank input, and a single-element list when the
    text already fits in one window.
    """
    text = text or ""
    if not text.strip():
        return []
    toks = _ENC.encode(text)
    if len(toks) <= target:
        return [text]

    step = max(1, target - overlap)
    pieces: list[str] = []
    start = 0
    while start < len(toks):
        window = toks[start : start + target]
        pieces.append(_ENC.decode(window).strip())
        start += step
    return [p for p in pieces if p]
