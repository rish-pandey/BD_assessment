"""Synthesis agent: compose a grounded, cited answer from the assembled context.

Hard rules in the prompt: answer only from context, cite with the ``[n]`` markers,
and refuse ("I don't know ...") when the context doesn't support an answer. A
separate ``smalltalk`` node handles greetings so the refusal rule stays strict.
"""

from __future__ import annotations

from src.graph.state import GraphState
from src.llm.provider import get_llm

_IDK = "I don't know based on the provided documents."

_SYNTH_SYSTEM = (
    "You are a careful document-QA assistant. Answer the user's question using "
    "ONLY the numbered context below. Cite every claim with its source marker "
    "like [1] or [2] (use [T] for table/SQL results). Be concise and factual. "
    f'If the context does not contain the answer, reply EXACTLY: "{_IDK}" '
    "Do not use outside knowledge."
)

_SMALLTALK_SYSTEM = (
    "You are DocChat, a friendly assistant that answers questions grounded in "
    "the user's uploaded files. Reply briefly and, if relevant, invite the user "
    "to ask about their documents. Do not invent document contents."
)


def _recent_history(state: GraphState, n: int = 4) -> list[dict]:
    hist = state.get("history") or []
    return hist[-n:]


def synthesize_node(state: GraphState) -> dict:
    context = state.get("context", "").strip()
    if not context:
        return {"answer": _IDK, "trace": ["synthesis -> no context, refusing"]}

    messages = [{"role": "system", "content": _SYNTH_SYSTEM}]
    messages += _recent_history(state)
    messages.append({
        "role": "user",
        "content": f"Context:\n{context}\n\nQuestion: {state['question']}\n\nAnswer:",
    })

    # Search retrieved chunks for an associated image_path (VLM support)
    from pathlib import Path
    from src.config import get_settings
    settings = get_settings()

    image_path = None
    vlm_supported = True
    if settings.llm.provider == "ollama" and not any(k in settings.llm.model.lower() for k in ("llava", "vision", "vl")):
        vlm_supported = False

    if vlm_supported:
        hits = state.get("retrieved") or []
        for sc in hits:
            meta = {}
            if hasattr(sc, "chunk") and sc.chunk and hasattr(sc.chunk, "meta"):
                meta = sc.chunk.meta
            elif isinstance(sc, dict):
                meta = sc.get("chunk", {}).get("meta", {})
            
            path_str = meta.get("image_path") if isinstance(meta, dict) else None
            if path_str and Path(path_str).exists():
                image_path = Path(path_str)
                break

    answer = None
    trace_msg = "synthesis -> drafted answer"
    if image_path:
        try:
            answer = get_llm().chat_vision(messages, image_path)
            trace_msg = f"synthesis -> visual draft answer using VLM with {image_path.name}"
        except Exception as err:
            trace_msg = f"synthesis -> visual VLM failed ({err}), falling back to text"

    if answer is None:
        answer = get_llm().chat(messages)

    return {"answer": answer.strip(), "trace": [trace_msg]}


def smalltalk_node(state: GraphState) -> dict:
    messages = [{"role": "system", "content": _SMALLTALK_SYSTEM}]
    messages += _recent_history(state)
    messages.append({"role": "user", "content": state["question"]})
    answer = get_llm().chat(messages, max_tokens=200)
    return {
        "answer": answer.strip(),
        "citations": [],
        "confidence": 1.0,
        "verified": True,
        "grounded": True,
        "trace": ["smalltalk -> direct reply"],
    }
