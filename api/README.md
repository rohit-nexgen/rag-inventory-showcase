# RAG Inventory Showcase - Backend API

FastAPI backend for the RAG-powered inventory question-answering and document
intelligence demo (5,200-item inventory). This folder (`api/`) holds the backend
API layer: endpoints, API-key authentication, rate limiting, and the
request/response contracts.

## Endpoints

| Method | Path | Purpose | Auth |
|---|---|---|---|
| GET | `/health` | Liveness check; reports which backend serves inventory, QA and documents | No (per-IP rate limit) |
| GET | `/docs`, `/redoc`, `/openapi.json` | OpenAPI documentation | No |
| GET | `/api/v1/inventory` | List / search / filter / sort inventory with pagination | `X-API-Key` |
| GET | `/api/v1/inventory/categories` | Distinct categories and total item count | `X-API-Key` |
| GET | `/api/v1/inventory/{item_id}` | Look up one item by id or SKU | `X-API-Key` |
| POST | `/api/v1/ask` | Ask a question about the inventory / documents (RAG) | `X-API-Key` |
| POST | `/api/v1/documents` | Upload and ingest a text document (multipart `file`, optional JSON `metadata` form field) | `X-API-Key` |
| GET | `/api/v1/documents` | List ingested documents | `X-API-Key` |
| GET | `/api/v1/documents/{document_id}` | Document metadata | `X-API-Key` |
| DELETE | `/api/v1/documents/{document_id}` | Delete an uploaded document | `X-API-Key` |

### `GET /api/v1/inventory` query parameters

| Param | Description |
|---|---|
| `q` | keyword search (max 200 chars) |
| `category`, `warehouse` | exact, case-insensitive filters |
| `min_price`, `max_price` | price range (>= 0) |
| `in_stock` | `true` = available (quantity > 0), `false` = quantity 0 |
| `sort_by` | `sku` (default), `name`, `category`, `price`, `quantity`, `warehouse`, `updated_at` |
| `sort_order` | `asc` (default) or `desc` |
| `page` | >= 1 (default 1) |
| `page_size` | 1-100 (default 25) |

Response: `{items: [...], pagination: {page, page_size, total_items, total_pages, has_next, has_prev}, filters, sort, backend}`.
Each item has `id`, `sku`, `name`, `category`, `price`, `quantity`, `warehouse`, ... plus any extra dataset columns (e.g. `supplier`, `stock_status`, `synthetic`).

### `POST /api/v1/ask`

Request: `{"question": "What is the reorder policy?", "top_k": 5, "filters": {"category": "Lighting"}, "include_documents": true}`
(`question` 3-1000 chars, `top_k` 1-20).

Response: `{question, answer, sources: [...], backend, llm_generated, document_matches, extra, latency_ms}`.
`llm_generated` is `false` whenever the answer comes from an offline extractive model or the local fallback, so template answers are never presented as LLM output.

## Errors

Every error uses one envelope:

```json
{"error": {"code": "validation_error", "message": "Request validation failed", "details": [...]}, "request_id": "..."}
```

| Status | code | When |
|---|---|---|
| 401 | `unauthorized` | missing or invalid `X-API-Key` |
| 404 | `not_found` | unknown item, document or route |
| 413 | `payload_too_large` | upload over `RAG_MAX_UPLOAD_BYTES` (default 5 MiB) |
| 415 | `unsupported_media_type` | upload is not .txt/.md/.csv/.json/.tsv/.log |
| 422 | `validation_error` | invalid query/body/form input |
| 429 | `rate_limited` | limit exceeded; `Retry-After` header in seconds |
| 503 | `service_unavailable` | RAG or ingestion backend raised an error |

## Authentication

Send the key in the `X-API-Key` header. Keys are read at startup from:

1. `RAG_API_KEYS` - comma-separated keys in the environment, and/or
2. a key file **outside the repository**: `RAG_API_KEYS_FILE`, default `~/.config/rag-inventory-showcase/api_keys` (one key per line, `#` comments).

If no keys are configured, every protected route returns 401. Keys are compared in constant time and only a hash of the key is used as the rate-limit identity. Never commit keys; `api/.gitignore` excludes `.env`, `*.key`, `api_keys` and similar files.

Generate a local demo key (written with 0600 permissions; refuses paths inside the repo):

```bash
python api/scripts/generate_demo_key.py
```

## Rate limiting

In-memory sliding window, per process (fine for a demo; use a shared store such as Redis for multiple workers).

* Requests with a valid key: limited per key - `RAG_RATE_LIMIT_REQUESTS` (default 60) per window.
* Everything else (health, docs, missing/invalid key): limited per client IP - `RAG_RATE_LIMIT_ANON_REQUESTS` (default 30) per window.
* Window: `RAG_RATE_LIMIT_WINDOW_SECONDS` (default 60).
* Over the limit: `429` with `Retry-After`. Every response carries `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`.

## Run

```bash
cd /workspace/github-projects/rag-inventory-showcase
python3 -m venv api/.venv            # or: uv venv api/.venv
api/.venv/bin/python -m pip install -r api/requirements.txt   # or: uv pip install --python api/.venv/bin/python -r api/requirements.txt
python api/scripts/generate_demo_key.py

PYTHONPATH=api:. api/.venv/bin/python -m uvicorn inventory_api.main:app --host 127.0.0.1 --port 8000
```

Then open http://127.0.0.1:8000/docs and click **Authorize** to enter the key.

```bash
curl -s http://127.0.0.1:8000/health
curl -s -H "X-API-Key: $KEY" "http://127.0.0.1:8000/api/v1/inventory?category=Lighting&sort_by=price&sort_order=desc&page_size=5"
curl -s -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"question":"What is the reorder policy?"}' http://127.0.0.1:8000/api/v1/ask
curl -s -H "X-API-Key: $KEY" -F "file=@notes.md" http://127.0.0.1:8000/api/v1/documents
```

## Test

```bash
cd /workspace/github-projects/rag-inventory-showcase/api
PYTHONPATH=.:.. .venv/bin/python -m pytest -q
```

## Integration points (LangMind / DataForge)

`inventory_api/integrations.py` discovers providers at startup and adapts them to the API contracts in `inventory_api/interfaces.py`. `/health` shows which backend is active.

Current wiring: LangMind's `rag_inventory.api_adapter` is auto-detected -
`get_inventory_repository()` backs the inventory endpoints and `get_qa_pipeline()` backs `/ask`.
Uploaded documents are chunked with LangMind's `text_document_to_chunks` and indexed into the same hybrid retriever (`inventory_api/langmind_documents.py`), so `/ask` can retrieve them. If DataForge drops `data/inventory.csv` (or another CSV) in the project, LangMind's `resolve_inventory_path` picks it up automatically.

Overrides (environment):

* `RAG_INTEGRATION_MODULE=package.module` - one module exposing several components
* `RAG_INVENTORY_PROVIDER`, `RAG_QA_PROVIDER`, `RAG_DOCUMENT_PROVIDER` - `package.module:attribute`
* `RAG_INVENTORY_DATA=/path/items.json|csv` - load inventory from a file when no provider is found
* `RAG_DISABLE_FALLBACK=1` - fail at startup instead of using the fallback

Recognised names: repository `get_inventory_repository`, `inventory_repository`, `repository`, `get_repository`, `load_inventory`; QA `get_qa_pipeline`, `get_answerer`, `qa_pipeline`, `pipeline`, `answerer`, `answer_question`, `ask`, `answer`; documents `get_document_store`, `document_store`, `ingest_document`. Providers can be objects, classes, or zero-argument factories; methods may be sync or async; results may be dicts, dataclasses, pydantic models, LangChain Documents, or `(items, total)` tuples.

**Local fallback** (`inventory_api/fallback.py`): used only when no provider is found. It serves a generated synthetic 5,200-item sample and answers with lexical keyword retrieval plus template text prefixed `[Local fallback: keyword retrieval with a template answer, not LLM output]`. It is not LLM output.

## Layout

```
api/
  inventory_api/      app package (main, auth, rate_limit, schemas, errors, config, integrations, fallback, langmind_documents)
  scripts/generate_demo_key.py
  tests/              pytest + FastAPI TestClient
  requirements.txt
  README.md
```
