# ResearchMind project instructions

## Project

Build ResearchMind as a modular, production-oriented AI research assistant using RAG and agentic workflows. Target capabilities include multi-PDF ingestion, text extraction and preprocessing, intelligent chunking, embeddings, vector storage, semantic retrieval, grounded question answering and citations, retrieval evaluation and hallucination checks, Streamlit UI, FastAPI backend, automated tests, and Docker deployment.

## Engineering rules

- Work only inside this project directory. Do not modify unrelated projects or their environments.
- Use the existing `.venv`; do not recreate it without a demonstrated need.
- Inspect existing files before editing. Preserve existing work and avoid duplicate code, files, and configuration.
- Prefer compatible, stable dependencies. Establish compatibility and necessity before installing anything.
- Write modular, maintainable Python with PEP 8 style and appropriate type hints.
- Never hardcode API keys or credentials.
- Never invent evaluation results. Add meaningful tests where appropriate and run only relevant tests after each implementation stage.
- Avoid repeatedly scanning or testing unchanged files.
- Do not commit, push, publish, or delete files without explicit approval.

## Current implementation

- `src/` contains the reusable ingestion, chunking, embedding, storage,
  retrieval, RAG, LangGraph, and evaluation layers.
- `api/` owns backend configuration, dependency injection, HTTP schemas, and
  routes. `app/` is the Streamlit HTTPX client; keep pipeline work behind the
  API boundary.
- Use `src.config.Settings` for API, storage, and frontend settings, and the
  existing generation settings for LLM configuration. Keep `.env` local and
  update `.env.example` when adding configuration.
- Persistent PDFs and Chroma data live under configured `data/` paths. Never
  clear, replace, or delete existing user documents, vector records, or reports.
- Evaluation reports use unique names under `artifacts/evaluations/`; do not
  overwrite prior reports.
- Keep tests offline: mock LLM requests and model inference. Do not make paid
  API calls or download model weights during QA without explicit approval.
- Use pytest temporary paths for generated PDFs/databases; never point tests at
  the project's persistent Chroma directory.

## Verification

- The project targets Python 3.12 and the existing `.venv`.
- Run only relevant tests while iterating. For final verification, run the
  project tests, Ruff, formatting checks on changed files, and `pip check`.
- Docker verification is only complete when Docker commands actually run; do
  not report YAML parsing as an image/compose runtime test.

## Collaboration

- Make sensible engineering decisions independently; ask questions only when genuinely blocked.
- Keep updates and final reports concise, including changed files, commands run, and test results when applicable.
