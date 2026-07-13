"""DocChat — Streamlit UI for the multi-agent document chat system.

Run with:  streamlit run app.py

Left panel uploads/indexes files; the main panel is a grounded chat that shows
each answer's citations, confidence, route, and the agents' reasoning trace.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.config import get_settings
from src.graph.pipeline import run
from src.ingestion.loaders import SUPPORTED_EXTENSIONS
from src.ingestion.pipeline import ingest_file
from src.retrieval.hybrid import get_retriever

st.set_page_config(page_title="DocChat — Multi-Agent Document Chat", page_icon="📄", layout="wide")

SETTINGS = get_settings()
UPLOAD_DIR = SETTINGS.abspath(SETTINGS.paths.uploads)
# Streamlit's uploader wants extensions without the leading dot.
UPLOAD_TYPES = [e.lstrip(".") for e in SUPPORTED_EXTENSIONS]


@st.cache_resource(show_spinner="Loading models (first run downloads them)...")
def _retriever():
    """Warm the retriever (embedder + store + BM25) once per process."""
    return get_retriever()


def _index_files(paths: list[Path]) -> list[str]:
    """Ingest + index a list of files; return human-readable status lines."""
    retriever = _retriever()
    report: list[str] = []
    for p in paths:
        result = ingest_file(p)
        if not result.ok:
            report.append(f"❌ {p.name}: {result.error}")
            continue
        retriever.add(result.chunks)
        st.session_state.indexed_files.add(p.name)
        report.append(f"✅ {p.name}: {len(result.chunks)} chunks"
                      + (f", {len(result.tables)} table(s)" if result.tables else ""))
    return report


def _confidence_badge(conf: float, verified: bool) -> str:
    if not verified:
        return f"🔴 unverified ({conf:.0%})"
    if conf >= 0.75:
        return f"🟢 high ({conf:.0%})"
    if conf >= 0.5:
        return f"🟡 medium ({conf:.0%})"
    return f"🟠 low ({conf:.0%})"


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
if "messages" not in st.session_state:
    st.session_state.messages = []          # [{role, content, meta?}]
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = set()

# --------------------------------------------------------------------------- #
# Sidebar — ingestion & controls
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.title("📄 DocChat")
    st.caption(f"Backend: **{SETTINGS.llm.provider}** · `{SETTINGS.llm.model}`")

    st.subheader("1 · Add documents")
    uploaded = st.file_uploader(
        "Upload files", type=UPLOAD_TYPES, accept_multiple_files=True,
        label_visibility="collapsed",
    )
    col_a, col_b = st.columns(2)
    if col_a.button("Index uploaded", use_container_width=True, disabled=not uploaded):
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []
        for uf in uploaded:
            dest = UPLOAD_DIR / uf.name
            dest.write_bytes(uf.getbuffer())
            saved.append(dest)
        with st.spinner("Indexing..."):
            for line in _index_files(saved):
                st.write(line)

    if col_b.button("Load samples", use_container_width=True):
        samples = sorted((SETTINGS.abspath("data/samples")).glob("*"))
        with st.spinner("Indexing samples..."):
            for line in _index_files([p for p in samples if p.is_file()]):
                st.write(line)

    st.divider()
    st.subheader("2 · Index status")
    total = _retriever().count()
    st.metric("Chunks indexed", total)
    if st.session_state.indexed_files:
        st.write("**Files:**")
        for name in sorted(st.session_state.indexed_files):
            st.write(f"• {name}")

    if st.button("🗑️ Clear index", use_container_width=True):
        _retriever().reset()
        st.session_state.indexed_files = set()
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Supported: " + ", ".join(UPLOAD_TYPES))

# --------------------------------------------------------------------------- #
# Main — chat
# --------------------------------------------------------------------------- #
st.title("Chat with your documents")
if _retriever().count() == 0:
    st.info("👈 Upload files or click **Load samples** to get started.")

# Replay history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        meta = msg.get("meta")
        if meta:
            st.caption(
                f"{_confidence_badge(meta['confidence'], meta['verified'])} · "
                f"route: `{meta['route']}`"
            )
            if meta.get("citations"):
                with st.expander(f"📚 Sources ({len(meta['citations'])})"):
                    for c in meta["citations"]:
                        st.markdown(f"**[{c['marker']}]** `{c['location']}` "
                                    f"· {c['type']} · score {c.get('score', 0)}")
            if meta.get("trace"):
                with st.expander("🧠 Reasoning trace"):
                    st.code("\n".join(meta["trace"]))

# New turn
if prompt := st.chat_input("Ask about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages[:-1]]
    with st.chat_message("assistant"):
        with st.spinner("Thinking (router → agents → verify)..."):
            try:
                result = run(prompt, history=history)
            except Exception as err:  # noqa: BLE001
                result = {"answer": f"⚠️ Error: {err}", "route": "error",
                          "citations": [], "confidence": 0.0, "verified": False, "trace": []}
        st.markdown(result["answer"])
        st.caption(
            f"{_confidence_badge(result['confidence'], result['verified'])} · "
            f"route: `{result['route']}`"
        )
        if result.get("citations"):
            with st.expander(f"📚 Sources ({len(result['citations'])})"):
                for c in result["citations"]:
                    st.markdown(f"**[{c['marker']}]** `{c['location']}` "
                                f"· {c['type']} · score {c.get('score', 0)}")
        if result.get("trace"):
            with st.expander("🧠 Reasoning trace"):
                st.code("\n".join(result["trace"]))

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "meta": {
            "route": result["route"],
            "confidence": result["confidence"],
            "verified": result["verified"],
            "citations": result.get("citations", []),
            "trace": result.get("trace", []),
        },
    })
