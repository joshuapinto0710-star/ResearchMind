# ResearchMind

ResearchMind is a local-first research assistant that indexes PDF papers,
retrieves relevant passages, and generates answers with source references. It
combines a modular Python RAG pipeline with a FastAPI backend and Streamlit UI.

> ResearchMind is a portfolio/demo application. It does not include
> authentication or production access controls.

## Problem

Research across multiple papers often means repeatedly searching long PDFs and
manually tracking where evidence came from. ResearchMind creates a searchable
local collection and returns answers tied to the retrieved paper passages and
page numbers.

## Features

- Upload one or more PDFs through the Streamlit UI.
- Extract text page by page; report unreadable and text-empty documents.
- Create traceable overlapping chunks with deterministic IDs.
- Generate normalized Sentence Transformer embeddings on CPU.
- Store vectors, source text, and metadata in persistent local ChromaDB.
- Retrieve by semantic similarity and run bounded LangGraph research flow.
- Generate structured, source-grounded answers through Gemini or OpenAI.
- Validate answer citations against retrieved chunk IDs and metadata.
- Evaluate retrieval, answers, citations, and latency against human-reviewed
  JSON/JSONL datasets; export JSON and CSV reports.
- Use the same ingestion and question-answering services through FastAPI or
  Streamlit.

## Architecture

```mermaid
flowchart LR
    PDF[PDF uploads] --> API[FastAPI]
    API --> ING[Ingestion]
    ING --> CH[Chunking]
    CH --> EMB[Sentence Transformer embeddings]
    EMB --> DB[(Persistent ChromaDB)]
    UI[Streamlit frontend] -->|HTTPX| API
    API --> RET[Semantic retrieval]
    DB --> RET
    RET --> WF[Bounded LangGraph workflow]
    WF --> RAG[RAG context and answer]
    RAG --> LLM[Configured LLM API]
    WF --> CIT[Validated source citations]
    CIT --> API
    API --> UI
    DATA[Reviewed evaluation data] --> EVAL[Evaluation runner]
    RET --> EVAL
    WF --> EVAL
```

Document processing, retrieval, generation, and evaluation are separate
modules. The Streamlit application calls the API; it does not open ChromaDB or
run the AI pipeline directly.

## Technology

- Python 3.12
- PyMuPDF and LangChain text splitters
- Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`) on CPU
- ChromaDB persistent local storage
- FastAPI, Pydantic Settings, and HTTPX
- Google Gen AI SDK (Gemini Interactions API), OpenAI Responses API, and LangGraph
- Streamlit
- pytest and Ruff

Dependencies are pinned in `requirements.txt` and `requirements-dev.txt`.
`uvicorn` is a direct runtime dependency for the API entry point.

## Project layout

```text
api/                 FastAPI application, routes, schemas, dependencies
app/                 Streamlit UI and HTTPX API client
src/ingestion/       Page-aware PDF text extraction
src/chunking/        Traceable recursive text splitting
src/embeddings/      Lazy, normalized sentence embeddings
src/vector_store/    Persistent ChromaDB storage
src/retrieval/       Semantic retrieval
src/generation/      RAG context, LLM client, response/citation models
src/agents/          Bounded LangGraph research workflow
src/evaluation/      Dataset, metrics, benchmark, report exports
tests/               Unit, API, UI, and pipeline integration tests
data/                Local documents and vector database; ignored by Git
artifacts/evaluations/ Generated benchmark reports; ignored by Git
```

## Setup

Use Python 3.12. The project currently uses the existing `.venv`; for a fresh
checkout in PowerShell, create an environment and install the pinned
development requirements:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

The default provider is Gemini. In `.env`, set `LLM_PROVIDER=gemini` and replace
the `GEMINI_API_KEY` placeholder with your key from Google AI Studio. Keep the
key in `.env` only; it is excluded from Git and Docker build contexts. Do not
put credentials in source files or image build arguments. To use the retained
OpenAI integration, set `LLM_PROVIDER=openai` and configure `OPENAI_API_KEY`.

The embedding model is loaded lazily. If its weights are not already cached,
the first indexing/query operation that needs embeddings downloads the model.
Unit and integration tests use a fake encoder and do not download model weights.

## Configuration

`src.config.Settings` validates the application configuration. `.env.example`
is the reference list. Important settings include:

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `gemini` | Answer provider: `gemini` or `openai` |
| `GEMINI_API_KEY` | unset | Gemini credential, used by the backend only |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Gemini answer generation model |
| `OPENAI_API_KEY` | unset | Optional OpenAI credential |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI answer generation model |
| `LLM_TEMPERATURE` | `0.0` | Generation temperature for either provider |
| `LLM_MAX_OUTPUT_TOKENS` | `1000` | Maximum answer output tokens |
| `LLM_TIMEOUT_SECONDS` | `30` | Request timeout for the selected provider |
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | API bind address |
| `STREAMLIT_API_BASE_URL` | `http://127.0.0.1:8000` | Frontend API URL |
| `STREAMLIT_REQUEST_TIMEOUT_SECONDS` | `300` | Frontend HTTPX timeout |
| `CHROMA_PERSIST_DIRECTORY` | `data/vector_store` | Persistent ChromaDB location |
| `CHROMA_COLLECTION_NAME` | `researchmind_vectors` | ChromaDB collection |
| `DOCUMENT_STORAGE_DIRECTORY` | `data/documents` | Uploaded source PDFs |
| `UPLOAD_MAX_SIZE_BYTES` | `52428800` | Maximum PDF size per request |
| `ALLOWED_FILE_TYPES` | `pdf` | Currently only PDF ingestion is supported |
| `CORS_ORIGINS` | local Streamlit origins | JSON list of browser origins allowed by API |
| `LOG_LEVEL` | `INFO` | Structured backend log level |

Other RAG settings such as `RAG_TOP_K` and `RAG_CONTEXT_CHAR_BUDGET` are
documented in `.env.example` and validated by the generation settings.

## Run locally

Start FastAPI in one PowerShell terminal:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m api
```

Start Streamlit in a second terminal:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

Open <http://localhost:8501>. The backend listens on the configured host and
port; the frontend uses `STREAMLIT_API_BASE_URL`. The first embedding operation
may require network access to fetch model weights. Answer generation requires a
valid credential for the selected provider and can incur provider charges.

## Docker

With Docker Engine and Compose installed, configure `.env` as above and run:

```powershell
docker build -t researchmind:local .
docker compose up --build
```

The frontend is available at <http://localhost:8501>. Compose starts a
non-root Python 3.12 API container and Streamlit container, uses health checks,
and provides persistent named volumes for ChromaDB and uploaded PDFs. The
frontend connects to `http://api:<API_PORT>` over the Compose network. `.env`,
`.venv`, local data, tests, and generated reports are excluded from the image
build context; Compose injects backend environment at runtime.

To stop services while preserving volumes, use:

```powershell
docker compose stop
```

The application never deletes existing vector database contents.

## API

FastAPI OpenAPI documentation is served at `/docs`.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Application name and version |
| `GET` | `/health` | Process liveness |
| `GET` | `/ready` | Configuration and vector-store readiness; no paid LLM call |
| `POST` | `/documents/upload` | Upload one PDF as multipart field `file` |
| `POST` | `/query` | Run the bounded research workflow for a question |
| `GET` | `/documents` | Collection name, vector count, and embedding dimension |

Responses and errors include a request ID; the API also returns it in
`X-Request-ID`. Errors are sanitized and do not include traceback or PDF
contents. `/documents` reads collection summary information rather than
enumerating every vector record.

Check service status locally:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/ready
```

The readiness check confirms required configuration and local vector-store
access. It does not load/download embedding weights or call the LLM.

## Evaluation

`src.evaluation` accepts reviewer-labeled JSON or JSONL datasets. Each question
may specify relevant chunk IDs, source document/page, an expected answer, and
reference keywords. Create these labels from reviewed evidence; the repository
does not include fabricated ground truth.

The runner reports Precision@K, Recall@K, MRR, Hit Rate@K, lexical answer
coverage/presence, citation presence/validity/metadata consistency, and
available stage/workflow latencies. Chunk IDs are the primary retrieval
relevance labels. If relevant chunk IDs are absent, Recall@K is `null`. Answer
coverage is a deterministic lexical heuristic; these metrics do not establish
factual correctness or citation entailment.

Retrieval-only evaluation is the default and does not invoke an LLM. Full
workflow evaluation requires an explicit `full_pipeline=True` and may incur
charges. Reports are written to unique JSON and CSV files under
`artifacts/evaluations/` unless `output_directory=None` is specified. Prior
reports are not overwritten.

### Synthetic retrieval benchmark

On 2026-12-18, a retrieval-only run used three manually reviewed questions
based on the clearly labelled synthetic E2E PDF. It evaluated six retrievals
for K values 1 and 3 with the local MiniLM embeddings. The small sample is a
pipeline smoke benchmark, not a representative quality estimate.

| K | Precision@K | Recall@K | MRR | Hit Rate@K |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.333 | 0.333 | 0.333 | 0.333 |
| 3 | 0.222 | 0.667 | 0.500 | 0.667 |

Answer and citation metrics are unavailable because this was a retrieval-only
run. The JSON and CSV reports are stored locally under
`artifacts/evaluations/` and are excluded from Git. The first retrieval
included model initialization, so the aggregate latency is a cold-start
measurement and should not be treated as steady-state performance.

Example:

```python
from src.evaluation import BenchmarkRunner, EvaluationDataset
from src.retrieval import SemanticRetriever

dataset = EvaluationDataset.load("data/evaluation/reviewed_questions.json")
report = BenchmarkRunner(dataset, SemanticRetriever()).run(
    top_k_values=(1, 3, 5)
)
print(report.to_dict())
```

## Screenshots

These are genuine local application screenshots. The ingestion image shows the
successful indexing of three pages and three chunks. The final authorized
Gemini request timed out, so no successful answer or citation screenshot is
presented.

![ResearchMind dashboard and collection metrics](docs/screenshots/dashboard-live-20261218.jpg)

![Successful synthetic PDF ingestion](docs/screenshots/ingestion-success-20261218.jpg)

![FastAPI OpenAPI documentation](docs/screenshots/api-docs-20261218.jpg)

The query failure diagnostic capture is available at
`docs/screenshots/query-failure-20261218.jpg` for local troubleshooting. It
shows the generic timeout error and request ID, not an answer or citation.

## Testing and quality checks

From the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check api app src tests
.\.venv\Scripts\ruff.exe format --check api app src\config.py src\evaluation tests\test_api.py tests\test_api_client.py tests\test_dashboard.py tests\test_evaluation.py tests\test_end_to_end.py
.\.venv\Scripts\python.exe -m pip check
```

Unit and integration tests generate synthetic PDFs and use temporary Chroma
databases. Embedding and LLM calls are mocked. No test result should be
interpreted as real model quality or a production performance benchmark.

Latest local verification on Python 3.12.10: 175 tests passed; Ruff lint,
formatting checks on the documented modules, and `pip check` passed. Tests use
a synthetic encoder and mock LLM, so they do not verify real answer generation.
Two separately authorized live Gemini requests timed out before returning a
response; neither was retried. Docker is unavailable in the current
environment.

### Gemini generation diagnostic

The configured provider is Gemini and the model is `gemini-3.8-flash`; a
credential was present without logging its value. The checked-in/local
configuration defaults to `LLM_TIMEOUT_SECONDS=30`. The final authorized test
ran FastAPI with a process-scoped 60-second override, leaving `.env` unchanged.
The installed `google-genai` Interactions client interprets its per-call timeout
in seconds. DNS, TCP port 443, and TLS negotiation to Google's API host
succeeded, but this does not authenticate or call the API. Both authorized
live tests timed out while reading the TLS connection. The latest request was
classified as `llm_timeout`; it returned no answer or citations and was not
retried. The precise cause (local network path versus remote service delay)
and project-specific access/quota remain unconfirmed. Google currently
includes `gemini-3.8-flash` in its [Gemini API examples](https://ai.google.dev/gemini-api/docs).

## Security and limitations

- This application is intended for trusted local/demo use. It has no
  authentication, authorization, multi-user isolation, or TLS termination.
- CORS defaults to the local Streamlit origins; review it before exposing the
  API to another network.
- Upload validation checks configured size, file extension, and actual PDF
  readability. Source files and vectors persist on disk and need appropriate
  host/volume access controls and backups.
- Scanned PDFs are not OCR-processed. Complex layouts and tables may not
  extract in reading order.
- The CPU embedding model must be available locally or fetched on first use.
- LLM answers are constrained to retrieved context and citations are checked
  against supplied chunk IDs, but automated checks cannot prove each claim is
  factually supported.
- Evaluation quality depends on the coverage and correctness of human-reviewed
  labels. The small synthetic smoke scores above should not be generalized to
  other papers or questions.

## Future improvements

- Add OCR behind an explicit configurable ingestion option.
- Add authentication and authorization before multi-user or network-facing
  deployment.
- Build a reviewed, versioned benchmark set from suitable research documents.
- Add tokenizer-aware chunk sizing and evaluate retrieval against the reviewed
  dataset.
- Exercise Docker image and Compose startup in a Docker-enabled CI environment.
