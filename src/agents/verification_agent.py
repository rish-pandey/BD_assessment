"""Verification agent: self-check the answer against its context.

Guards against hallucination by asking the LLM whether every claim in the draft
is supported by the retrieved context, then blending that judgement with the
retrieval signal into a 0-1 confidence. Low confidence triggers a retry (handled
by the graph) and ultimately a graceful "I don't know".
"""

from __future__ import annotations

import math

from src.config import get_settings
from src.graph.state import GraphState
from src.llm.provider import get_llm

_IDK = "I don't know based on the provided documents."

_VERIFY_SYSTEM = (
    "You are a strict fact-checker. Given a QUESTION, an ANSWER, and the CONTEXT "
    "the answer must be grounded in, decide whether every factual claim in the "
    "answer is directly supported by the context. Reply with JSON: "
    '{"supported": true|false, "confidence": 0.0-1.0, "reason": "<short>"}. '
    "Be conservative: if a claim is not clearly in the context, set supported=false."
)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def verify_node(state: GraphState) -> dict:
    answer = state.get("answer", "").strip()
    context = state.get("context", "").strip()
    cfg = get_settings().agents.verification

    # An explicit refusal is "correct" behaviour — accept it, don't retry.
    if answer == _IDK or not answer:
        return {"verified": True, "grounded": True, "confidence": 0.0,
                "trace": ["verify -> refusal accepted"]}
    if not context:
        return {"verified": False, "grounded": False, "confidence": 0.0,
                "retries": state.get("retries", 0) + 1,
                "trace": ["verify -> no context"]}

    try:
        verdict = get_llm().chat_json(
            [{"role": "system", "content": _VERIFY_SYSTEM},
             {"role": "user", "content":
                 f"QUESTION: {state['question']}\n\nANSWER: {answer}\n\nCONTEXT:\n{context}"}],
            temperature=0.0,
        )
        supported = bool(verdict.get("supported", False))
        llm_conf = float(verdict.get("confidence", 0.0))
    except Exception:  # noqa: BLE001
        supported, llm_conf = False, 0.0

    # Blend LLM judgement with the top retrieval score (rerank logit -> 0..1).
    hits = state.get("retrieved") or []
    top = max((h.score for h in hits), default=None)
    retr_conf = _sigmoid(top) if top is not None else 0.5
    confidence = round(0.6 * llm_conf + 0.4 * retr_conf, 3)

    verified = supported and confidence >= cfg.min_confidence
    out = {
        "grounded": supported,
        "confidence": confidence,
        "verified": verified,
        "trace": [f"verify -> supported={supported} conf={confidence}"],
    }
    if not verified:
        out["retries"] = state.get("retries", 0) + 1
    return out
