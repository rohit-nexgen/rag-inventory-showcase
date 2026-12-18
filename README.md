# rag-inventory-showcase

This repository is a proof-of-concept demo.

A retrieval-augmented generation (RAG) question-answering and document intelligence demo for inventory data. It uses a synthetic inventory catalog of 5,200 items, labeled as synthetic, and demonstrates listing, filtering, and sorting inventory, answering questions about it, and working with uploaded documents.

## What it includes

- `rag_inventory/`: retrieval, prompt chains, inventory sorting and categorization, and the synthetic catalog and documents in `rag_inventory/data/`.
- `api/inventory_api/`: a FastAPI backend.
- `tests_rag_inventory/`: tests for the RAG package.
- `api/tests/`: tests for the backend API.
- `data/synthetic/`: synthetic evaluation questions, dataset metadata, the evaluation data generator, and `validate_datasets.py`.
- `rag_inventory/reports/`: evaluation questions and evaluation results.

By default, the RAG logic runs offline with local retrieval and a local LangChain chat model. OpenAI is used only when it is explicitly requested and `OPENAI_API_KEY` is set.

## Tech stack

Python, FastAPI, LangChain, scikit-learn, NumPy, and optionally the OpenAI API. Docker and GitHub Actions are used for packaging and continuous integration.

## API endpoints

- `GET /health`
- `GET /api/v1/inventory`: list, search, filter, and sort inventory items
- `GET /api/v1/inventory/categories`
- `GET /api/v1/inventory/{item_id}`
- `POST /api/v1/ask`: ask a question about the inventory
- `POST /api/v1/documents`, `GET /api/v1/documents`, `GET /api/v1/documents/{document_id}`, and `DELETE /api/v1/documents/{document_id}`

Interactive API documentation is available at `/docs` while the server is running. Endpoints other than the health check require an API key in the `X-API-Key` header.

## Setup without Docker

Requires Python 3.12 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r api/requirements.txt langchain-openai
cp .env.example .env
uvicorn inventory_api.main:app --app-dir api --host 127.0.0.1 --port 8000
```

The backend dependencies are listed in `api/requirements.txt`.

Set `RAG_API_KEYS` in `.env` to one or more comma-separated API keys before calling the protected endpoints. Then open `http://127.0.0.1:8000/health` to check that the service is running.

## Run with Docker

```bash
cp .env.example .env
docker compose up --build
```

## Tests

```bash
(cd api && pytest -q)
pytest -q tests_rag_inventory
python3 data/synthetic/validate_datasets.py
```

This is a proof of concept, so some tests may still fail.

## Configuration

`.env.example` lists the environment variables, including `OPENAI_API_KEY` and the `RAG_` settings for API keys, rate limits, upload size, and data sources. Keep real keys in `.env`, which is excluded from Git.

## Continuous integration

`.github/workflows/ci.yml` runs linting and tests and builds the Docker image without pushing it to a registry. `deploy/` contains deployment notes and example hosting templates that are not applied automatically.
