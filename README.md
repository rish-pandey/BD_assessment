# DocChat — Multi-Format, Multi-Agent Document Chat

A local-first, **multi-agent** system that ingests many file formats and holds a
grounded, cited conversation across them. Built for the BD AI Engineer case
study (Option 1). Runs fully offline on open-source models; an optional free
hosted backend (Groq) makes the live demo fast on modest hardware.

> **Status:** 🚧 under active development. See the [build plan](#build-plan).

---

## Why this over a single-prompt RAG bot

- **Specialised agents, not one mega-prompt** — a router sends each question to
  the right worker (text retrieval, spreadsheet SQL, or image OCR), and a
  verification agent gates the final answer.
- **Hybrid retrieval + reranking** — dense (bge embeddings) *and* keyword (BM25)
  fused with RRF, then cross-encoder reranked, for accuracy on both fuzzy and
  exact-term queries.
- **Trustworthy by design** — every claim carries a citation (file + page), a
  confidence score is computed, and low-support answers degrade gracefully to
  "I don't know" instead of hallucinating.
- **Swappable model backend** — one interface drives local Ollama or hosted
  Groq; no code changes to switch. Fully open-source, no paid keys required.

## Architecture

```
                        ┌──────────────┐
   upload files ──────▶ │  Ingestion   │  parse → layout-aware chunk → embed
                        │  (per-format)│  → Chroma (dense) + BM25 (sparse)
                        └──────────────┘
                                │
  user query ──▶ ┌────────────────────────────────────────┐
                 │              LangGraph                    │
                 │   Router ──┬─▶ Retrieval Agent (hybrid    │
                 │            │      + rerank + citations)    │
                 │            ├─▶ Table/Data Agent (DuckDB    │
                 │            │      text-to-SQL)             │
                 │            └─▶ Vision/OCR Agent            │
                 │                   │                        │
                 │              Synthesis Agent               │
                 │                   │                        │
                 │        Verification / Confidence ──┐ low   │
                 │        → "I don't know" gate       │ conf? │
                 │                   ▲────────────────┘ retry │
                 └────────────────────────────────────────┘
                                │
                  grounded answer + citations + confidence
```

See [`docs/architecture.md`](docs/architecture.md) for the detailed design.

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Orchestration | LangGraph | Explicit agent state-graph + retry loop |
| LLM | Ollama `qwen2.5:3b` (local) / Groq Llama 3.x (hosted) | Open-source, no paid key, swappable |
| Embeddings | `bge-small-en-v1.5` | Fast, strong on CPU |
| Vector store | Chroma (embedded) | Zero-ops, persistent |
| Retrieval | Chroma + BM25 → RRF → `bge-reranker-base` | Semantic + keyword accuracy |
| Tables | pandas + DuckDB (text-to-SQL) | Real structured Q&A |
| OCR | Tesseract | Local image/scanned-doc text |
| UI | Streamlit | Fast, demo-friendly |

## Setup

> Requires **Python 3.11+** (developed/tested on 3.14), plus **Ollama** (local
> LLM) and **Tesseract OCR** (image/scanned-doc text) installed on the machine.

```bash
# 1. Create the environment (Windows / PowerShell shown)
python -m venv myvenv
myvenv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Pull a local model (default backend)
ollama pull qwen2.5:3b-instruct

# 3. Configure
copy .env.example .env      # edit if using Groq or a custom Tesseract path

# 4. Try ingestion on the bundled samples (works today, no LLM needed)
python -m src.ingestion.pipeline data/samples/sales.csv data/samples/report.md

# 5. Run the app (once the UI lands)
streamlit run app.py
```

To use the fast hosted path instead of local: set `LLM_PROVIDER=groq` and
`GROQ_API_KEY=...` (free key from https://console.groq.com) in `.env`.

## Supported formats (current scope)

Documents (PDF, DOCX, PPTX, TXT, Markdown) · Spreadsheets (CSV, XLSX) ·
Images (OCR) · Code files (20+ languages) · HTML (bonus). Audio/video
transcripts are future work.

## Build plan

- [x] **Ingestion** — all core formats + layout-aware chunking (built & verified)
- [ ] **Day 1** — Embeddings + Chroma index + hybrid retrieval
- [ ] **Day 2** — Hybrid retrieval + rerank; Table agent; LangGraph skeleton
- [ ] **Day 3** — Vision/OCR agent; verification + confidence; memory; retry loop
- [ ] **Day 4** — Streamlit UI; robustness; README + diagram; tests
- [ ] **Day 5** — Dockerfile; demo dataset; recording; fast-follow formats

## Design decisions & trade-offs

_To be expanded as the system is built._ Key early calls:

- **Small local model + optional hosted backend.** Target hardware is CPU-only
  (i5-6200U, 12 GB RAM); a 3B model keeps it usable offline, while the Groq
  option keeps the live demo responsive without violating the open-source rule.
- **Chroma over a server DB (Qdrant/Weaviate).** Embedded = one fewer moving
  part for a reproducible demo; revisit if scaling past a few thousand chunks.

## Known limitations & future work

_To be expanded._ Notably: deep chart/figure *understanding* (vs. OCR) needs a
vision model that's impractical on CPU — documented as future work.

## License

Open-source components only. See individual library licenses.
