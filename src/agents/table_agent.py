"""Table/Data agent: real structured Q&A over spreadsheets via DuckDB.

Two layers:
  * :class:`TableRegistry` — loads CSV/XLSX sources into an in-memory DuckDB
    connection and runs *validated, read-only* SQL. This layer is fully
    testable without an LLM.
  * :class:`TableAgent` — generates SQL from a natural-language question using
    the LLM, executes it via the registry, and self-corrects once on error.

Safety: only a single ``SELECT``/``WITH`` statement is allowed; any DDL/DML or
multi-statement input is rejected, and a row ``LIMIT`` is enforced.
"""

from __future__ import annotations

import re

from src.ingestion.models import Chunk
from src.llm.provider import get_llm
from src.utils.logging import get_logger

log = get_logger("table_agent")

_MAX_ROWS = 100
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|copy|pragma|install|load|"
    r"export|replace|truncate|grant|revoke)\b",
    re.IGNORECASE,
)


def _safe_name(source_file: str, sheet: str | None) -> str:
    """Turn a file/sheet into a valid SQL identifier."""
    base = source_file.rsplit(".", 1)[0]
    if sheet:
        base = f"{base}_{sheet}"
    name = re.sub(r"\W+", "_", base).strip("_").lower()
    return name if name and not name[0].isdigit() else f"t_{name}"


class UnsafeSQLError(ValueError):
    """Raised when generated SQL is not a single read-only SELECT."""


def _validate_sql(sql: str) -> str:
    """Ensure a single read-only SELECT/WITH statement; enforce a LIMIT."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeSQLError("empty SQL")
    if ";" in cleaned:
        raise UnsafeSQLError("multiple statements are not allowed")
    if not re.match(r"(?is)^\s*(with|select)\b", cleaned):
        raise UnsafeSQLError("only SELECT/WITH queries are allowed")
    if _FORBIDDEN.search(cleaned):
        raise UnsafeSQLError("query contains a forbidden keyword")
    if not re.search(r"(?is)\blimit\b\s+\d+", cleaned):
        cleaned += f" LIMIT {_MAX_ROWS}"
    return cleaned


class TableRegistry:
    """In-memory DuckDB connection holding all ingested tabular sources."""

    def __init__(self) -> None:
        import duckdb

        self.con = duckdb.connect(":memory:")
        self.tables: dict[str, dict] = {}

    def register_sources(self, sources: list[dict]) -> None:
        """Register table-source descriptors (from ingestion) as DuckDB views."""
        import pandas as pd

        for s in sources:
            path = s.get("path")
            if not path:
                continue
            name = _safe_name(s.get("source_file", "table"), s.get("sheet"))
            if name in self.tables:
                continue
            try:
                if str(path).lower().endswith((".xlsx", ".xls")):
                    df = pd.read_excel(path, sheet_name=s.get("sheet") or 0)
                else:
                    df = pd.read_csv(path)
            except Exception as err:  # noqa: BLE001
                log.warning("Could not load table %s: %s", path, err)
                continue
            df.columns = [str(c) for c in df.columns]
            self.con.register(name, df)
            self.tables[name] = {
                "columns": list(df.columns),
                "dtypes": {c: str(df[c].dtype) for c in df.columns},
                "n_rows": int(len(df)),
                "source": s.get("source_file"),
                "sheet": s.get("sheet"),
            }

    def schema_text(self) -> str:
        """Human/LLM-readable schema of every registered table."""
        if not self.tables:
            return "(no tables registered)"
        lines = []
        for name, meta in self.tables.items():
            cols = ", ".join(f"{c} {meta['dtypes'][c]}" for c in meta["columns"])
            src = meta["source"] + (f" [{meta['sheet']}]" if meta["sheet"] else "")
            lines.append(f'- table "{name}" (from {src}, {meta["n_rows"]} rows): {cols}')
        return "\n".join(lines)

    def run_sql(self, sql: str) -> tuple[list[str], list[list]]:
        """Validate and execute SQL; return (columns, rows)."""
        safe = _validate_sql(sql)
        cur = self.con.execute(safe)
        cols = [d[0] for d in cur.description]
        rows = [list(r) for r in cur.fetchall()]
        return cols, rows

    @property
    def is_empty(self) -> bool:
        return not self.tables


def result_to_markdown(cols: list[str], rows: list[list], max_rows: int = 20) -> str:
    """Render a SQL result set as a compact markdown table."""
    if not cols:
        return "(no result)"
    head = rows[:max_rows]
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    out += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in head]
    if len(rows) > max_rows:
        out.append(f"_({len(rows) - max_rows} more rows)_")
    return "\n".join(out)


_SQL_SYSTEM = (
    "You are a precise data analyst. Given a DuckDB SQL schema and a question, "
    "write ONE read-only SQL query (SELECT/WITH only) that answers it. "
    "Use exact table and column names from the schema. "
    "For text/string filters, match case-insensitively (use ILIKE or lower()). "
    "Return ONLY the SQL, no prose."
)


class TableAgent:
    """LLM text-to-SQL over the registry, with one self-correction retry."""

    def __init__(self, registry: TableRegistry) -> None:
        self.registry = registry
        self.llm = get_llm()

    def _generate_sql(self, question: str, error: str | None = None) -> str:
        prompt = (
            f"Schema:\n{self.registry.schema_text()}\n\n"
            f"Question: {question}\n"
        )
        if error:
            prompt += f"\nYour previous query failed with: {error}\nFix it. "
        prompt += "\nSQL:"
        raw = self.llm.chat(
            [{"role": "system", "content": _SQL_SYSTEM},
             {"role": "user", "content": prompt}],
            temperature=0.0,
        )
        # Strip code fences / stray prose, keep from the first SELECT/WITH.
        raw = re.sub(r"```(?:sql)?", "", raw).strip()
        m = re.search(r"(?is)\b(with|select)\b.*", raw)
        return m.group(0).strip() if m else raw

    def answer(self, question: str) -> dict:
        """Return {answer_markdown, sql, columns, rows, error}."""
        if self.registry.is_empty:
            return {"answer_markdown": "", "sql": "", "columns": [], "rows": [],
                    "error": "no tables available"}

        error: str | None = None
        for attempt in range(2):  # generate -> execute -> (self-correct once)
            sql = self._generate_sql(question, error)
            try:
                cols, rows = self.registry.run_sql(sql)
                return {
                    "answer_markdown": result_to_markdown(cols, rows),
                    "sql": sql, "columns": cols, "rows": rows, "error": None,
                }
            except Exception as err:  # noqa: BLE001
                error = str(err)
                log.info("SQL attempt %d failed: %s", attempt + 1, error)
        return {"answer_markdown": "", "sql": sql, "columns": [], "rows": [],
                "error": error}


def build_registry_from_chunks(chunks: list[Chunk]) -> TableRegistry:
    """Convenience: build a registry from ingested table chunks."""
    sources = [
        {
            "source_file": c.source_file,
            "path": c.meta.get("path"),
            "sheet": c.meta.get("sheet"),
        }
        for c in chunks
        if c.type.value == "table" and c.meta.get("kind") == "table_source"
    ]
    reg = TableRegistry()
    reg.register_sources(sources)
    return reg


# Cached registry, rebuilt from the vector store whenever its size changes so
# newly-uploaded spreadsheets become queryable without a manual refresh.
_registry_cache: dict = {"count": -1, "reg": None}


def get_registry() -> TableRegistry:
    """Return a registry reflecting the current contents of the vector store."""
    from src.retrieval.hybrid import get_retriever

    chunks = get_retriever().store.get_all_chunks()
    if _registry_cache["reg"] is None or _registry_cache["count"] != len(chunks):
        _registry_cache["reg"] = build_registry_from_chunks(chunks)
        _registry_cache["count"] = len(chunks)
    return _registry_cache["reg"]


def table_node(state) -> dict:
    """LangGraph node: run the Table agent and expose its result as context.

    An error *or an empty result set* is treated as "not answered here" (empty
    context), which lets the graph fall back to document retrieval instead of
    emitting a bare "I don't know".
    """
    result = TableAgent(get_registry()).answer(state["question"])
    if result["error"] or not result["rows"]:
        reason = result["error"] or "no matching rows"
        return {"table_result": result, "context": "",
                "citations": [], "trace": [f"table -> {reason} (fallback)"]}
    context = (
        "[T] Result of a SQL query over the uploaded spreadsheet(s):\n"
        f"SQL: {result['sql']}\n\n{result['answer_markdown']}"
    )
    citation = [{"marker": "T", "location": "spreadsheet SQL query",
                 "source_file": "(tables)", "page": None,
                 "section": None, "type": "table", "score": 1.0}]
    return {"table_result": result, "context": context, "citations": citation,
            "trace": [f"table -> {len(result['rows'])} rows via SQL"]}
