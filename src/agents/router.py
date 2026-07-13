"""Router agent: decide which worker handles the question.

Routes:
  * ``table``     — aggregations/lookups over spreadsheet data (→ Table agent)
  * ``retrieval`` — anything answered from document/image/code content
  * ``smalltalk`` — greetings/meta with no document grounding needed

The LLM classifies; deterministic guards fix obvious cases (no tables loaded →
never route to ``table``) so a shaky small model can't derail the pipeline.
"""

from __future__ import annotations

from src.agents.table_agent import get_registry
from src.graph.state import GraphState
from src.llm.provider import get_llm

VALID = {"table", "retrieval", "smalltalk"}

_SYSTEM = (
    "You route a user's question to one handler. Reply with JSON "
    '{"route": "<table|retrieval|smalltalk>"}.\n'
    "- table: needs computation/aggregation/lookup over structured spreadsheet "
    "data (sums, counts, averages, filters, group-by, comparisons across rows).\n"
    "- retrieval: answered from document text, code, or image content.\n"
    "- smalltalk: greeting or small talk needing no documents.\n"
    "Choose exactly one."
)


def route_node(state: GraphState) -> dict:
    question = state["question"]
    has_tables = not get_registry().is_empty

    hint = "Tables ARE available." if has_tables else "No tables are loaded."
    try:
        data = get_llm().chat_json(
            [{"role": "system", "content": _SYSTEM},
             {"role": "user", "content": f"{hint}\nQuestion: {question}"}],
            temperature=0.0,
        )
        route = str(data.get("route", "")).strip().lower()
    except Exception:  # noqa: BLE001 — never let routing crash the graph
        route = ""

    if route not in VALID:
        route = "retrieval"                    # safe default
    if route == "table" and not has_tables:
        route = "retrieval"                    # can't use a table that isn't there

    return {"route": route, "trace": [f"router -> {route}"]}


def pick_route(state: GraphState) -> str:
    """Conditional-edge selector; returns a key in the router's path map."""
    return state.get("route", "retrieval")
