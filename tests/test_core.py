"""Offline unit tests for the deterministic core (no LLM / no network).

Covers the pieces most likely to regress silently: token splitting, per-format
ingestion, layout-aware chunking, SQL safety, table execution, and RRF fusion.

    pytest -q
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agents.table_agent import (
    UnsafeSQLError,
    _validate_sql,
    build_registry_from_chunks,
    result_to_markdown,
)
from src.ingestion.models import ChunkType
from src.ingestion.pipeline import ingest_file
from src.retrieval.hybrid import _rrf
from src.utils.tokens import count_tokens, split_by_tokens

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


# --- token splitting -------------------------------------------------------- #
def test_token_split_respects_target_and_overlaps():
    text = " ".join(f"word{i}" for i in range(600))
    pieces = split_by_tokens(text, target=100, overlap=20)
    assert len(pieces) > 1
    assert all(count_tokens(p) <= 100 for p in pieces)


def test_token_split_edge_cases():
    assert split_by_tokens("hello world", 100, 10) == ["hello world"]
    assert split_by_tokens("   ", 100, 10) == []


# --- ingestion / chunking --------------------------------------------------- #
def test_ingest_csv_makes_one_whole_table_chunk():
    res = ingest_file(SAMPLES / "sales.csv")
    assert res.ok
    assert len(res.chunks) == 1
    assert res.chunks[0].type == ChunkType.TABLE
    assert res.tables and res.tables[0]["path"]


def test_ingest_markdown_keeps_sections():
    res = ingest_file(SAMPLES / "report.md")
    assert res.ok
    assert all(c.type == ChunkType.TEXT for c in res.chunks)
    assert any(c.section for c in res.chunks)


def test_ingest_code_tags_language():
    res = ingest_file(SAMPLES / "example.py")
    assert res.ok
    assert res.chunks[0].type == ChunkType.CODE
    assert res.chunks[0].meta.get("language") == "py"


def test_chunk_location_is_citable():
    res = ingest_file(SAMPLES / "report.md")
    assert "report.md" in res.chunks[0].location


def test_unsupported_format_fails_gracefully(tmp_path):
    p = tmp_path / "data.xyz"
    p.write_text("hello")
    res = ingest_file(p)
    assert not res.ok
    assert "Unsupported" in (res.error or "")


# --- SQL safety + execution ------------------------------------------------- #
@pytest.mark.parametrize("bad", [
    "DROP TABLE t",
    "delete from t",
    "update t set x = 1",
    "select 1; select 2",
])
def test_sql_guard_blocks_dangerous(bad):
    with pytest.raises(UnsafeSQLError):
        _validate_sql(bad)


def test_sql_guard_injects_and_preserves_limit():
    assert "LIMIT" in _validate_sql("SELECT * FROM t").upper()
    assert _validate_sql("SELECT * FROM t LIMIT 5").upper().count("LIMIT") == 1


def test_table_registry_runs_aggregation():
    res = ingest_file(SAMPLES / "sales.csv")
    reg = build_registry_from_chunks(res.chunks)
    cols, rows = reg.run_sql(
        "SELECT region, SUM(revenue) AS total FROM sales GROUP BY region ORDER BY total DESC"
    )
    assert cols[0] == "region"
    totals = {r[0]: r[1] for r in rows}
    assert totals["South"] == 5400
    assert totals["North"] == 4200


def test_result_to_markdown_shape():
    md = result_to_markdown(["a", "b"], [[1, 2], [3, 4]])
    assert "| a | b |" in md
    assert "| 1 | 2 |" in md


# --- fusion ----------------------------------------------------------------- #
def test_rrf_rewards_items_ranked_by_both():
    dense = ["a", "b", "c"]
    sparse = ["b", "d", "a"]
    scores = _rrf([dense, sparse], k=60)
    assert scores["b"] > scores["c"]   # b is top-ranked in both lists
    assert scores["a"] > scores["d"]   # a appears in both; d in only one
