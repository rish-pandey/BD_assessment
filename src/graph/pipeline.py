"""LangGraph wiring of the multi-agent pipeline.

    START → router ─┬─ smalltalk ───────────────→ END
                    ├─ retrieval → synthesis → verify ─┬─(ok)────────→ END
                    └─ table ────→ synthesis → verify ─┼─(retry)→ retrieval
                                                        └─(exhausted)→ idk → END

The Critic (verify) loop is the "agentic feedback" the brief asks for: a weak,
unsupported answer is sent back for a broadened retrieval pass, and if it still
can't be grounded the pipeline degrades gracefully to "I don't know".
"""

from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from src.agents.retrieval_agent import retrieve_node
from src.agents.router import pick_route, route_node
from src.agents.synthesis_agent import smalltalk_node, synthesize_node
from src.agents.table_agent import table_node
from src.agents.verification_agent import verify_node
from src.config import get_settings
from src.graph.state import GraphState
from src.utils.logging import get_logger

log = get_logger("pipeline")

_IDK = "I don't know based on the provided documents."


def finalize_idk_node(state: GraphState) -> dict:
    """Terminal graceful-refusal node when the answer can't be grounded."""
    return {
        "answer": _IDK,
        "verified": False,
        "grounded": False,
        "confidence": min(state.get("confidence", 0.0), 0.3),
        "trace": ["finalize -> graceful 'I don't know'"],
    }


def after_table(state: GraphState) -> str:
    """If the SQL produced rows, synthesize; otherwise fall back to retrieval."""
    tr = state.get("table_result") or {}
    return "synthesize" if tr.get("rows") else "retrieve"


def after_verify(state: GraphState) -> str:
    """Conditional edge out of verify: end, retry, or give up gracefully."""
    if state.get("verified"):
        return "end"
    if state.get("retries", 0) <= get_settings().agents.verification.max_retries:
        return "retry"
    return "idk"


@lru_cache(maxsize=1)
def get_pipeline():
    """Build and compile the graph once."""
    g = StateGraph(GraphState)
    g.add_node("router", route_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("table", table_node)
    g.add_node("synthesize", synthesize_node)
    g.add_node("verify", verify_node)
    g.add_node("smalltalk", smalltalk_node)
    g.add_node("finalize_idk", finalize_idk_node)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", pick_route, {
        "retrieval": "retrieve",
        "table": "table",
        "smalltalk": "smalltalk",
    })
    g.add_edge("retrieve", "synthesize")
    g.add_conditional_edges("table", after_table, {
        "synthesize": "synthesize",
        "retrieve": "retrieve",
    })
    g.add_edge("synthesize", "verify")
    g.add_conditional_edges("verify", after_verify, {
        "retry": "retrieve",
        "idk": "finalize_idk",
        "end": END,
    })
    g.add_edge("smalltalk", END)
    g.add_edge("finalize_idk", END)
    return g.compile()


def run(question: str, history: list[dict] | None = None,
        file_names: list[str] | None = None) -> dict:
    """Answer one question through the multi-agent pipeline."""
    init: GraphState = {
        "question": question,
        "history": history or [],
        "file_names": file_names,
        "retries": 0,
        "trace": [],
    }
    final = get_pipeline().invoke(init)
    return {
        "answer": final.get("answer", ""),
        "route": final.get("route", ""),
        "citations": final.get("citations", []),
        "confidence": final.get("confidence", 0.0),
        "verified": final.get("verified", False),
        "grounded": final.get("grounded", False),
        "table_result": final.get("table_result"),
        "trace": final.get("trace", []),
    }


def _main() -> None:
    """End-to-end smoke test: ingest + index samples, then ask questions."""
    import glob
    import sys

    # LLM answers may contain smart quotes / em-dashes; force UTF-8 on Windows.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

    from src.ingestion.pipeline import ingest_paths
    from src.retrieval.hybrid import get_retriever

    retriever = get_retriever()
    if retriever.count() == 0:
        chunks = [c for r in ingest_paths(sorted(glob.glob("data/samples/*"))) for c in r.chunks]
        retriever.add(chunks)
    print(f"store has {retriever.count()} chunks\n")

    for q in [
        "What was the total revenue for the South region?",   # table
        "Which region underperformed and what should we do?",  # retrieval
        "What is the capital of France?",                      # should refuse
        "hi there!",                                           # smalltalk
    ]:
        r = run(q)
        print(f"Q: {q}")
        print(f"  route={r['route']}  verified={r['verified']}  conf={r['confidence']}")
        print(f"  answer: {r['answer'][:200]}")
        if r["citations"]:
            print(f"  cites : {[c['location'] for c in r['citations']]}")
        print(f"  trace : {' | '.join(r['trace'])}\n")


if __name__ == "__main__":
    _main()
