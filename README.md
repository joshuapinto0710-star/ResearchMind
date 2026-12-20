# ResearchMind

ResearchMind is a local-first, citation-grounded research assistant that indexes
PDF papers, retrieves relevant passages with semantic search, and generates
structured answers backed by validated source references. It pairs a modular
Python RAG pipeline with a FastAPI backend and a Streamlit web workspace.

> ResearchMind is a portfolio/demo application for trusted local use. It does
> not include authentication, multi-user isolation, or production access controls.

## Problem

Research across multiple PDF papers often requires searching long documents
repeatedly and manually verifying where each claim came from. ResearchMind
builds a persistent local vector index and returns structured answers tied
strictly to retrieved chunk IDs, filenames, and page numbers.

## Key Features

- Upload one or more PDFs through the Streamlit UI or FastAPI endpoint.
- Extract text page by page with PyMuPDF; reject unreadable or text-empty PDFs.
- Split text into overlapping, traceable chunks with deterministic SHA-256 IDs.
- Generate normalized 384-dimensional Sentence Transformer embeddings on CPU.
- Persist vectors, chunk text, and metadata in local ChromaDB.
- Retrieve relevant passages by cosine similarity and run a bounded LangGraph workflow.
- Generate structured, source-grounded JSON answers through **Groq** (`openai/gpt-oss-120b`, verified live), **Gemini** (`gemini-3.8-flash` via `models.generate_content()`), or **OpenAI** (`gpt-4o-mini`).
- Validate every cited chunk ID against the retrieved context allowlist.
- Evaluate retrieval, answers, citations, and latency against human-reviewed JSON/JSONL datasets; export JSON and CSV reports.
- Run the same backend pipeline through FastAPI or the decoupled Streamlit UI.

## Architecture Overview

```mermaid
flowchart LR
    PDF[PDF Uploads] --> API[FastAPI Backend]
    API --> ING[PDF Ingestion<br/>PyMuPDF]
    ING --> CH[Chunking<br/>LangChain Splitters]
    CH --> EMB[Sentence Transformers<br/>all-MiniLM-L6-v2]
    EMB --> DB[(Persistent ChromaDB)]
    UI[Streamlit Dashboard] -->|HTTPX| API
    API --> RET[Semantic Retrieval]
    DB --> RET
    RET --> WF[Bounded LangGraph Workflow]
    WF --> RAG[Context Builder & RAG Generator]
    RAG --> LLM[Groq / Gemini / OpenAI]
    WF --> CIT[Allowlist Citation Validator]
    CIT --> API
    API --> UI
    DATA[Reviewed Evaluation Data] --> EVAL[Evaluation Runner]
    RET --> EVAL
    WF --> EVAL
```

The Streamlit frontend never accesses ChromaDB or LLM credentials directly—all
document indexing and question answering flows through FastAPI.

## Technology Stack

- **Runtime:** Python 3.12
- **PDF & Chunking:** PyMuPDF (`pymupdf`), LangChain text splitters
- **Embeddings:** Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`) on CPU (`torch`)
- **Vector Store:** Persistent local ChromaDB (`chromadb`)
- **Backend API:** FastAPI, Uvicorn, Pydantic Settings, HTTPX
- **Orchestration & LLMs:** LangGraph, OpenAI SDK (for Groq OpenAI-compatible API and OpenAI Responses API), Google Gen AI SDK (`models.generate_content()`)
- **Frontend:** Streamlit
- **Testing & Quality:** pytest, Ruff (lint + format)

Exact dependency versions are pinned in `requirements.txt` and `requirements-dev.txt`.

## Project Layout

```text
api/                 FastAPI application, routes, schemas, dependencies
app/                 Streamlit UI and HTTPX API client
src/ingestion/       Page-aware PDF text extraction
src/chunking/        Traceable recursive text splitting
src/embeddings/      Lazy, normalized sentence embeddings
src/vector_store/    Persistent ChromaDB storage
src/retrieval/       Semantic similarity retrieval
src/generation/      Context builder, Groq/Gemini/OpenAI clients, RAG & citations
src/agents/          Bounded LangGraph research workflow
src/evaluation/      Dataset loader, metrics, benchmark runner, JSON/CSV reports
docs/screenshots/    Verified live dashboard and API screenshots
tests/               Unit, API, UI, evaluation, and pipeline integration tests
data/                Local uploaded PDFs and ChromaDB store (ignored by Git)
artifacts/evaluations/ Generated benchmark reports (ignored by Git)
```

## Screenshots

All screenshots below are genuine captures from the live local application
running Groq (`openai/gpt-oss-120b`) against the indexed synthetic test PDFs.

### Dashboard overview
![ResearchMind dashboard overview](docs/screenshots/01-dashboard-overview.png)

### Document ingestion
![ResearchMind document ingestion tab](docs/screenshots/02-document-ingestion.png)

### Live RAG query success (Groq `openai/gpt-oss-120b`)
![ResearchMind live RAG answer and citations](docs/screenshots/03-rag-query-success.png)

### Retrieved source chunks and citation metadata
![ResearchMind expanded retrieval results](docs/screenshots/04-retrieval-results.png)

### FastAPI Swagger documentation
![FastAPI OpenAPI documentation](docs/screenshots/05-api-documentation.png)

### FastAPI readiness check
![FastAPI readiness response](docs/screenshots/06-api-health.png)

*(Earlier diagnostic screenshots from the 2026-12-18 Gemini investigation remain preserved in `docs/screenshots/*-20261218.jpg`.)*

## Installation & Setup (Windows PowerShell)

```powershell
# 1. Create and populate the Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# 2. Create your local environment file from the template
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Keep `.env` local only—it is excluded by `.gitignore` and `.dockerignore`. Do
not place API keys in source files or commit history.

## Environment Variable Configuration

`.env.example` lists every supported setting. Key options:

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `gemini` (`.env.example` sets `groq`) | Active provider: `groq`, `gemini`, or `openai` |
| `GROQ_API_KEY` | unset | Groq API key (backend only) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq chat completions model |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | Groq OpenAI-compatible endpoint |
| `GEMINI_API_KEY` | unset | Gemini API key (backend only) |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Gemini model via `models.generate_content()` |
| `OPENAI_API_KEY` | unset | Optional OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model |
| `LLM_TEMPERATURE` | `0.0` | Generation temperature |
| `LLM_MAX_OUTPUT_TOKENS` | `8192` | Maximum output tokens |
| `LLM_TIMEOUT_SECONDS` | `30` | Request timeout in seconds (1–120) |
| `RAG_TOP_K` | `5` | Number of chunks retrieved per query |
| `RAG_CONTEXT_CHAR_BUDGET` | `16000` | Maximum character budget for retrieved context |
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | FastAPI bind host and port |
| `STREAMLIT_API_BASE_URL` | `http://127.0.0.1:8000` | Backend URL used by Streamlit |
| `CHROMA_PERSIST_DIRECTORY` | `data/vector_store` | Persistent ChromaDB directory |
| `CHROMA_COLLECTION_NAME` | `researchmind_vectors` | ChromaDB collection name |
| `DOCUMENT_STORAGE_DIRECTORY` | `data/documents` | Uploaded PDF storage directory |
| `UPLOAD_MAX_SIZE_BYTES` | `52428800` | Maximum PDF size per upload (50 MB) |
| `ALLOWED_FILE_TYPES` | `pdf` | Supported upload extensions |
| `LOG_LEVEL` | `INFO` | Structured backend log level |

### Configuring Groq (recommended verified setup)

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your-groq-api-key
GROQ_MODEL=openai/gpt-oss-120b
```

Groq uses the already-installed `openai` SDK against
`https://api.groq.com/openai/v1` with strict JSON schema output, explicit
single-attempt behavior (`max_retries=0`), request-scoped client cleanup, and
sanitized error classification.

### Switching to Gemini

```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your-gemini-api-key
GEMINI_MODEL=gemini-3.8-flash
LLM_TIMEOUT_SECONDS=60
```

The Gemini client uses the official `google-genai` SDK's
`client.models.generate_content()` endpoint with millisecond `HttpOptions`
timeouts, single-attempt retry control, and structured JSON schema output.

## Running Locally

Start **FastAPI** in terminal 1:

```powershell
.\.venv\Scripts\python.exe -m api
```

Start **Streamlit** in terminal 2 (use `python -m streamlit` so the project root
is on `sys.path`):

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

- Streamlit workspace: <http://127.0.0.1:8501>
- FastAPI Swagger UI: <http://127.0.0.1:8000/docs>

### Docker (optional)

```powershell
docker build -t researchmind:local .
docker compose up --build
```

Docker Compose runs non-root Python 3.12 API and Streamlit containers with
persistent named volumes for ChromaDB and uploaded PDFs.

## PDF Ingestion & RAG Query Workflows

1. **Ingestion (`POST /documents/upload` or *Add papers* tab):**
   validates extension, size, and PDF readability → extracts text page by page
   with PyMuPDF → splits into overlapping chunks with deterministic chunk IDs →
   computes normalized MiniLM embeddings → persists to ChromaDB.
2. **Query (`POST /query` or *Ask papers* tab):**
   embeds the question → retrieves top-`k` chunks by cosine similarity → builds
   a context-budgeted JSON payload → runs the bounded LangGraph workflow →
   requests a structured JSON answer (`answer`, `insufficient_context`,
   `supporting_chunk_ids`) from the configured LLM → validates every cited chunk
   ID against the retrieved allowlist → returns the answer and source metadata.

## API Reference

Interactive OpenAPI documentation is available at `/docs`.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Application name and version |
| `GET` | `/health` | Process liveness |
| `GET` | `/ready` | Config and ChromaDB readiness (no LLM call) |
| `POST` | `/documents/upload` | Upload and index one PDF (`file` multipart field) |
| `POST` | `/query` | Execute the bounded RAG workflow for a question |
| `GET` | `/documents` | Collection summary (name, record count, embedding dim) |

All responses include `X-Request-ID`. Errors are sanitized to avoid leaking
stack traces, PDF contents, or credentials.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/ready
Invoke-RestMethod http://127.0.0.1:8000/documents
```

## Evaluation & Verification Results

### Live End-to-End Groq RAG Verification (2026-12-19)

Verified against the local `researchmind_vectors` collection (6 chunks across
2 synthetic test PDFs: `ResearchMind_Autonomous_E2E_20261218.pdf` and
`ResearchMind_Synthetic_Test_Material_7cde8f05a7cb.pdf`):

- **API verification (`POST /query`):**
  - Provider / Model: `groq` / `openai/gpt-oss-120b`
  - Status: `HTTP 200 OK` (`completion_status: "completed"`)
  - Retrieval: 5 semantic matches (`6717/16000` chars)
  - Groq generation latency: **~1.20 s** (`14.52 s` total including cold embedding load)
  - Validated citations: **3/3** (JSON schema + allowlist passed)
- **Streamlit UI verification (`http://127.0.0.1:8501`):**
  - Submitted `"In the synthetic protocol, which three indicators did the observer record using a fixed checklist?"`
  - Rendered answer: `"The observer recorded canopy cover, surface moisture, and visible litter."`
  - Displayed 2 cited passages (`ResearchMind_Autonomous_E2E_20261218.pdf · page 2`, `ResearchMind_Synthetic_Test_Material_7cde8f05a7cb.pdf · page 2`) with chunk IDs and verbatim passage text.
  - Groq generation latency: **~1.35 s** (`22.12 s` total including cold embedding load)

### Synthetic Retrieval Smoke Benchmark (2026-12-18)

A 3-question retrieval-only run (no LLM calls) against the synthetic E2E PDF:

| K | Precision@K | Recall@K | MRR | Hit Rate@K |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.333 | 0.333 | 0.333 | 0.333 |
| 3 | 0.222 | 0.667 | 0.500 | 0.667 |

> **Important:** All live checks and smoke benchmarks above used clearly marked
> synthetic test PDFs. They verify end-to-end pipeline correctness and citation
> wiring, **not** general-purpose research accuracy or production performance.

### Gemini Provider Note

Gemini (`gemini-3.8-flash`) was migrated from `interactions.create()` (which
timed out at 60 s) to `models.generate_content()` (verified returning `HTTP 200`
in an isolated probe at `41.7 s`). Subsequent production attempts returned
transient upstream `HTTP 503 UNAVAILABLE` responses from Google's servers, so
Groq (`openai/gpt-oss-120b`) is the recommended active provider. Full diagnostic
history is recorded in [execution-log.md](artifacts/execution-log.md).

## Testing & Quality Checks

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check api app src tests
.\.venv\Scripts\ruff.exe format --check api app src tests
.\.venv\Scripts\python.exe -m pip check
git diff --check
```

Unit and integration tests mock embeddings and LLM providers and use temporary
ChromaDB instances, so they run offline with zero API usage.

## Security Considerations

- Intended for trusted local/demo use; no authentication, authorization, or TLS termination.
- Credentials live only in `.env` and are excluded from Git and Docker build contexts.
- Logs sanitize exception messages and never print API keys, headers, or PDF contents.
- Upload validation enforces extension, size limit, and actual PDF readability.
- Citation allowlisting blocks hallucinated chunk IDs, but automated checks do not prove semantic entailment of every sentence.

## Known Limitations

- Streamlit citation expanders display filename, page number, chunk ID, and passage text, but do not currently display the cosine similarity score returned by the API.
- On narrower viewports with a vertical scrollbar, the `researchmind_vectors` collection metric label may truncate in the Streamlit metric card.
- Scanned/image-only PDFs are not OCR-processed.
- First query after server restart pays a cold-start load (~12–20 s) for `all-MiniLM-L6-v2` weights.

## Future Improvements

- Surface similarity scores inside Streamlit citation cards.
- Add optional OCR ingestion for scanned research PDFs.
- Add authentication and multi-user isolation before network-facing deployment.
- Build a larger, human-reviewed benchmark dataset from real academic papers.
- Run Docker build and Compose startup verification in CI.
