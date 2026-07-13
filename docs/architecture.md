# Architecture

DocChat is a **multi-agent RAG system**. Ingestion normalizes many file formats
into citable chunks; a hybrid retriever makes them searchable; and a LangGraph
state machine of specialized agents turns a question into a grounded, cited,
self-verified answer.

## End-to-end flow

```mermaid
flowchart TD
    subgraph Ingest["Ingestion (offline, no LLM)"]
        F[Files: PDF/DOCX/PPTX/CSV/XLSX/IMG/CODE/HTML] --> L[Format loaders]
        L --> C[Layout-aware chunking<br/>tables kept whole]
        C --> E[bge-small embeddings]
        E --> V[(Chroma<br/>dense)]
        C --> B[(BM25<br/>sparse)]
        C --> T[(DuckDB<br/>table sources)]
    end

    Q[User question] --> R{Router agent}
    R -->|smalltalk| ST[Direct reply]
    R -->|table| TA[Table/Data agent<br/>text-to-SQL over DuckDB]
    R -->|retrieval| RA[Retrieval agent<br/>hybrid + rerank]

    V --> RA
    B --> RA
    T --> TA

    RA --> SY[Synthesis agent<br/>grounded + cited]
    TA --> SY
    SY --> VE{Verification agent<br/>grounded? confidence?}
    VE -->|verified| OUT[Answer + citations + confidence]
    VE -->|weak, retries left| RA
    VE -->|exhausted| IDK[Graceful 'I don't know']
    ST --> OUT
    IDK --> OUT
```

## Components

### 1. Ingestion (`src/ingestion/`)
- **`loaders.py`** — one loader per format, each defensively wrapped so one bad
  page/sheet never aborts a file. PDFs use PyMuPDF for text + pdfplumber for
  tables, and fall back to **Tesseract OCR** on scanned pages. Spreadsheets are
  parsed to a schema+preview *and* keep a pointer to the source file so the
  Table agent can run real SQL later.
- **`chunking.py`** — **layout-aware**: tables are kept whole (never split);
  text/OCR/code are grouped by contiguous `(page, type, section)` runs and
  token-split with overlap, so a chunk never straddles a page boundary and
  citations stay precise.
- **`models.py`** — `Chunk` carries `source_file`, `page`, `section`, `type`
  and exposes a `location` label (e.g. `report.pdf (p.3)`) used for citations.

### 2. Retrieval (`src/retrieval/`)
Hybrid, because dense and sparse fail in opposite ways:
- **Dense** (`embeddings.py` + `vectorstore.py`) — bge-small vectors in Chroma
  (cosine). Great for paraphrase/semantics.
- **Sparse** (`bm25.py`) — BM25 over tokens. Great for exact terms, IDs, code.
- **Fusion** (`hybrid.py`) — **Reciprocal Rank Fusion** combines the two ranked
  lists without needing to calibrate incompatible score scales.
- **Rerank** (`rerank.py`) — a cross-encoder re-scores the fused shortlist by
  reading query+passage together (far more accurate than bi-encoder similarity).

### 3. Agents (`src/agents/`)
| Agent | Responsibility |
|-------|----------------|
| **Router** | Classify the query → `table` / `retrieval` / `smalltalk`, with deterministic guards (no tables loaded ⇒ never route to `table`). |
| **Retrieval** | Hybrid-search, assemble `[n]`-marked context + citation records. Broadens `k` on a retry. |
| **Table/Data** | LLM writes DuckDB SQL from the schema, executed under a **read-only, single-SELECT** guard with auto-`LIMIT`; **self-corrects once** on error. |
| **Synthesis** | Compose a concise answer **only** from context, citing `[n]`; refuse if unsupported. |
| **Verification** | Fact-check every claim against context; emit a blended **confidence** (0.6·LLM-judgement + 0.4·retrieval-score). Low confidence ⇒ retry ⇒ graceful refusal. |

### 4. Orchestration (`src/graph/`)
A **LangGraph** `StateGraph` wires the agents. The three-way conditional edge
out of *verify* is the **agentic feedback loop**: grounded → finish; weak →
loop back for a broadened retrieval pass; exhausted → return "I don't know".
State uses an additive reducer on `trace` so every node appends one reasoning
line (full transparency, surfaced in the UI).

### 5. LLM layer (`src/llm/provider.py`)
One OpenAI-compatible client drives **both** local Ollama and hosted Groq;
switching is a `.env` change. JSON helpers tolerate small-model quirks
(native JSON mode → regex fallback), with light retries.

## Key data contracts
- **Chunk** → `{id, text, source_file, file_type, type, page, section, meta}`
- **ScoredChunk** → `{chunk, score, retrievers}`
- **Pipeline result** → `{answer, route, citations[], confidence, verified,
  grounded, table_result, trace[]}`
