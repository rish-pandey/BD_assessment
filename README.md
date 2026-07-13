# DocChat — Multi-Format, Multi-Agent Document Chat

A **local-first, multi-agent** system that ingests many file formats and holds a
grounded, cited conversation across them — accurate, trustworthy, and fully
open-source. Built for the BD AI Engineer case study (Option 1).

It runs **100% offline** on open-source models (Ollama), and can optionally use a
**free** hosted backend (Groq) for a fast live demo — no paid API keys, either way.

---

## Highlights — what makes it better than a single-prompt RAG bot

- 🧭 **Specialized agents, not one mega-prompt.** A router sends each question to
  the right worker — document retrieval, spreadsheet **SQL**, or OCR — and a
  Critic verifies the answer before it's shown.
- 🔍 **Hybrid retrieval + reranking.** Dense (bge embeddings) **and** keyword
  (BM25), fused with Reciprocal Rank Fusion, then cross-encoder reranked — so it
  nails both fuzzy questions and exact-term lookups.
- 📊 **Real spreadsheet reasoning.** The Table agent writes **DuckDB SQL** over
  your CSV/XLSX (safe, read-only, self-correcting) — not a text dump of the table.
- 🛡️ **Trustworthy by design.** Every claim carries a **citation** (file + page),
  a **confidence score** is computed by a self-verification agent, and unsupported
  questions degrade gracefully to **"I don't know"** instead of hallucinating.
- 🔁 **Agentic feedback loop.** Weak answers are sent back for a broadened
  retrieval pass before the system gives up — visible in a per-answer trace.
- 🔌 **Swappable model backend.** One interface drives local Ollama or hosted
  Groq; switching is a `.env` change.

## Architecture

```mermaid
flowchart LR
    F[Files:<br/>PDF/DOCX/PPTX/<br/>CSV/XLSX/IMG/CODE] --> ING[Ingestion:<br/>parse + layout-aware chunk]
    ING --> IDX[(Chroma dense +<br/>BM25 sparse +<br/>DuckDB tables)]
    Q[Question] --> RT{Router}
    RT -->|retrieval| RA[Retrieval agent<br/>hybrid + rerank]
    RT -->|table| TA[Table agent<br/>text-to-SQL]
    RT -->|smalltalk| ST[Direct reply]
    IDX --> RA
    IDX --> TA
    RA --> SY[Synthesis<br/>grounded + cited]
    TA --> SY
    SY --> VE{Verify:<br/>grounded? confidence?}
    VE -->|ok| OUT[Answer + citations<br/>+ confidence]
    VE -->|weak| RA
    VE -->|exhausted| IDK["I don't know"]
```

Full write-up with component details: **[`docs/architecture.md`](docs/architecture.md)**.

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Orchestration | **LangGraph** | Explicit agent state-graph + retry loop |
| LLM | **Ollama `qwen2.5:3b`** (local) / **Groq Llama 3.x** (hosted) | Open-source, no paid key, swappable |
| Embeddings | **`bge-small-en-v1.5`** | Fast, strong on CPU (384-d) |
| Vector store | **Chroma** (embedded) | Zero-ops, persistent |
| Retrieval | Chroma + BM25 → **RRF** → **cross-encoder rerank** | Semantic + keyword accuracy |
| Tables | **pandas + DuckDB** (text-to-SQL) | Real structured Q&A |
| Parsing | PyMuPDF, pdfplumber, python-docx/pptx, openpyxl, **Tesseract** | Layout-aware, multi-format |
| UI | **Streamlit** | Fast, demo-friendly |

## Project structure

```
├── app.py                     # Streamlit UI
├── config.yaml                # tunable knobs (chunking, retrieval, thresholds)
├── .env.example               # backend selection + secrets template
├── Dockerfile / compose.yml   # one-command containerized run
├── docs/architecture.md       # detailed design + diagram
├── data/samples/              # bundled demo files
├── tests/test_core.py         # offline unit tests
└── src/
    ├── config.py              # typed settings (yaml + .env)
    ├── llm/provider.py        # swappable Ollama⇄Groq client
    ├── ingestion/             # loaders, layout-aware chunking, pipeline
    ├── retrieval/             # embeddings, Chroma, BM25, RRF, rerank
    ├── agents/                # router, retrieval, table, synthesis, verification
    └── graph/                 # LangGraph state + wiring
```

## Setup

Pick **one** path. Both are fully open-source and need no paid keys.

### Option A — Docker (one command) 🐳

Tesseract OCR and the ML models are baked into the image.

```bash
cp .env.example .env          # then set GROQ_API_KEY (free) OR LLM_PROVIDER=ollama
docker compose up --build
```
Open **http://localhost:8501**.

### Option B — Local (Python)

> Requires **Python 3.11+** (developed/tested on 3.14). Optional: **Ollama** for a
> fully-local LLM, **Tesseract OCR** for images.

```bash
python -m venv myvenv
myvenv\Scripts\Activate.ps1          # Windows PowerShell
#  source myvenv/bin/activate        # macOS/Linux
pip install -r requirements.txt

cp .env.example .env                 # configure a backend (below)
streamlit run app.py
```

### Choosing an LLM backend (edit `.env`)

- **Groq (fast, hosted, free)** — `LLM_PROVIDER=groq` and paste a free key from
  <https://console.groq.com/keys> into `GROQ_API_KEY`. Best for a smooth demo.
- **Ollama (fully offline)** — `LLM_PROVIDER=ollama`, then `ollama pull qwen2.5:3b-instruct`.
  100% local — the privacy advantage. (In Docker, point `OLLAMA_BASE_URL` at
  `http://host.docker.internal:11434/v1`.)

## Usage

1. In the sidebar, click **Load samples** (or upload your own files) → **Index uploaded**.
2. Ask questions in the chat box. Each answer shows a **confidence badge**, the
   **route** taken, expandable **Sources** (file + page), and a **reasoning trace**.

**Try these on the bundled samples:**
| Question | Demonstrates |
|---|---|
| `What was the total revenue for the South region?` | Table → DuckDB SQL |
| `Which region underperformed?` | Retrieval + citation to `report.md` |
| `Summarize the annual report` | Citation with **page number** (`report.pdf`) |
| `What does the fibonacci function do?` | Code understanding |
| `What is the capital of France?` | Graceful **"I don't know"** (no hallucination) |

**Confidence badges:** 🟢 high (≥75%) · 🟡 medium (50–74%) · 🟠 low (<50%) ·
🔴 unverified. The score blends the verifier's grounding judgement (60%) with the
retrieval strength (40%).

## Supported formats

Documents (PDF, DOCX, PPTX, TXT, Markdown) · Spreadsheets (CSV, XLSX) ·
Images (OCR) · Code files (20+ languages) · HTML. Audio/video transcripts are
future work.

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q          # 15 offline tests: chunking, ingestion, SQL safety, RRF
```

The agent modules also have runnable smoke tests:
`python -m src.ingestion.pipeline data/samples/sales.csv`,
`python -m src.retrieval.hybrid`, `python -m src.graph.pipeline`.

## Design decisions & trade-offs

- **Small local model + optional hosted backend.** The reference hardware is
  CPU-only (i5, 12 GB RAM, no GPU). A 3B model keeps it usable offline; the Groq
  option keeps the live demo responsive — without breaking the open-source rule.
  The `LLMProvider` abstraction means neither choice leaks into agent code.
- **Hybrid retrieval + RRF.** Dense retrieval misses exact tokens (IDs, code,
  rare terms); BM25 covers that. RRF fuses by *rank*, avoiding fragile score
  normalization between two very different scorers.
- **MiniLM reranker over bge-reranker-base.** The cross-encoder gives the biggest
  accuracy jump for the money; the ~80 MB MiniLM is fast on CPU, where the ~1.1 GB
  bge-reranker would stall. It's a one-line config swap on better hardware.
- **DuckDB text-to-SQL for tables.** Spreadsheets keep a pointer to their source
  file, so the Table agent runs *real* SQL (aggregations, joins) rather than
  hoping the LLM can read a pasted table. Execution is sandboxed to a single
  read-only `SELECT` with an auto-`LIMIT`.
- **Layout-aware chunking.** Tables are never split; text is chunked within page
  boundaries — which keeps citations precise (`report.pdf (p.3)`).
- **Chroma (embedded) over a DB server.** One fewer moving part for a reproducible
  demo. Revisit for larger corpora.
- **Verify-then-retry loop.** A cheap self-check catches ungrounded answers and
  either retries with broader retrieval or refuses — the core anti-hallucination
  mechanism.

## Known limitations & future work

- **Single-route per question (no fan-out).** A hybrid question ("which region
  underperformed *and what should we do*?") is sent to one worker. **Next:**
  let the router fan out to multiple agents and have Synthesis merge the results.
- **Vision = OCR, not chart understanding.** Images are OCR'd at ingestion; true
  figure/chart reasoning needs a VLM that's impractical CPU-only. **Next:** a
  Vision agent backed by a small VLM (or the hosted backend) for charts.
- **OCR needs the Tesseract binary** locally (bundled in Docker). Missing it
  degrades gracefully (the image is skipped with a warning).
- **Conversation memory is last-N turns**, not summarized long-term memory.
- **Reranking latency on CPU** grows with the candidate pool; tune
  `retrieval.rerank.candidates` in `config.yaml`.
- **No auth / multi-user isolation** — it's a single-user demo app.

## How the evaluation criteria are met

| Criterion | Where |
|---|---|
| Multi-agent architecture | LangGraph graph in `src/graph/`, agents in `src/agents/` |
| Robustness | Per-file/-page error isolation; graceful OCR + refusal fallbacks; 15 tests |
| Code quality | Typed, documented, modular; Pydantic models; unit tests |
| Demo runs | `streamlit run app.py` or `docker compose up`; verified end-to-end |
| README | This file + `docs/architecture.md` |
| Innovation | Hybrid+rerank, DuckDB SQL, self-verification confidence, retry loop |
| Open source | Ollama/Groq(free)/bge/Chroma/DuckDB — no paid keys; lock file included |

## License

Uses open-source components only; see individual library licenses.
