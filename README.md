# rag-inventory-showcase

This repository is a proof-of-concept demo.

RAG-powered question answering and document intelligence demo showing automated sorting of a 5,000+ item inventory, using LangChain (and optionally the OpenAI APIs).

> **The bundled inventory and documents are SYNTHETIC** (generated for demo purposes, not real inventory, no personal or lead data).

This README was started by the RAG/LLM logic work (LangMind). Other parts (backend API in `api/`, datasets in `data/`) have their own docs, e.g. `api/README.md` and `data/synthetic/README.md`.

<!-- LANGMIND-RAG-SECTION-START -->
## RAG logic: retrieval, prompt chains, and evaluation (`rag_inventory/`)

Offline-first. The default mode needs no API key, no network, and no model downloads.

### What it does
- **Data** (`rag_inventory/data.py`): loads inventory CSV files (common header aliases such as `sku`, `price`, `vendor` are accepted). Default order: `--csv PATH`, then `data/inventory.csv`, then another non-synthetic CSV in `data/`, then the bundled synthetic dataset `rag_inventory/data/synthetic_inventory_5200.csv` (5,200 items; file name, first comment line, `data_source=synthetic` column, CLI banner, and reports all label it synthetic). Text documents (`.md`/`.txt`) are loaded from `documents/` if present, else from `rag_inventory/data/synthetic_documents/`.
- **Retrieval** (`rag_inventory/retrieval.py`, `documents.py`): each item becomes a LangChain `Document` with metadata (category, supplier, warehouse, stock status, price, quantity); long documents are chunked. Hybrid retrieval combines TF-IDF cosine similarity (vector) with BM25 (keyword). Metadata filters: category, supplier, warehouse, stock status, min/max price. Metadata-only filtering and sorting is also available. Questions that name an item id (e.g. `SYN-00001`) get an exact id lookup.
- **Prompt chains** (`rag_inventory/chains.py`, `llm.py`): LangChain LCEL chains. The QA chain uses a prompt that requires answering only from the retrieved context, citing source ids like `[SYN-00001]`, and replying "I don't know: the answer is not in the provided context." when the answer is missing. The sorting chain classifies an item into one category. Offline, both run on `LocalExtractiveChatModel`, a deterministic local model implementing LangChain's `BaseChatModel`. It is **not an LLM**; answers are extractive templates.
- **Sorting** (`rag_inventory/sorting.py`): TF-IDF + logistic regression trained on a train split (regularization tuned on dev), plus a keyword-rule baseline. Items are grouped by predicted category.
- **Evaluation** (`rag_inventory/evaluation.py`): labeled synthetic questions; retrieval hit rate@k, recall@k, MRR; answer checks (expected facts present, citations refer to retrieved sources and to relevant sources); refusal rate on unanswerable questions; sorting accuracy and macro F1 on held-out items.
- **Document store** (`rag_inventory/docstore.py`): in-memory ingestion of text documents into the same retriever.
- **API adapter** (`rag_inventory/api_adapter.py`): `get_qa_pipeline`, `get_inventory_repository`, `get_document_store` for the backend in `api/`.

### Install
```bash
python3 -m venv .venv-langmind
. .venv-langmind/bin/activate
pip install -r requirements.txt        # or: pip install -r requirements-rag.txt
```
`.venv-langmind/` is a local virtual environment and should not be committed.

### Run offline
```bash
python -m rag_inventory demo                                   # QA, filtering, sorting
python -m rag_inventory ask "What is the unit price of SYN-00001?"
python -m rag_inventory ask "List safety gloves" --category "Safety Equipment" --stock-status in_stock
python -m rag_inventory ask "What is the standard supplier lead time?" --json
python -m rag_inventory sort                                   # group inventory by predicted category
python -m rag_inventory sort --text "Eco Mop Head Blue M1"     # categorize free text via the LangChain chain
python -m rag_inventory filter --category Lighting --max-price 20 --sort-by unit_price --desc
python -m rag_inventory evaluate                               # writes rag_inventory/reports/
python -m rag_inventory ask "..." --csv path/to/other_inventory.csv
```

### Optional OpenAI mode
Used only when **both** are true: you pass `--provider openai` **and** `OPENAI_API_KEY` is set. It is never selected automatically, even if the key is present.
```bash
pip install -r requirements-langmind-openai.txt
python -m rag_inventory ask "What is the unit price of SYN-00001?" --provider openai   # paid API call
```
This path has not been exercised here (no paid calls were made).

### Evaluation and leakage controls
Items are split by a stable hash of item id into train / dev / test. The sorter trains on train only; its regularization and the hybrid weight alpha are tuned on dev only; final metrics use the held-out test split. Dev (tuning) questions are generated from dev items and test questions from test items. Unanswerable questions carry split-specific markers, question sets are de-duplicated by normalized text (lowercase, whitespace collapsed), and a guard drops any test question that matches a dev question. Reports: `rag_inventory/reports/evaluation_report.json`, `evaluation_summary.md`, `evaluation_questions_dev_synthetic.jsonl`, `evaluation_questions_test_synthetic.jsonl`.

The synthetic categories are lexically distinct, so sorting accuracy on this data is saturated (1.0) and is not evidence of performance on real inventories.

### Tests
```bash
python -m pytest tests_rag_inventory -q
```
Tests block network access. The API-discovery test needs `fastapi` (installed in `api/.venv`), so run it with `api/.venv/bin/python -m pytest tests_rag_inventory -q` to include it.

### Backend integration
The backend discovers `rag_inventory.api_adapter` (`get_qa_pipeline`, `get_inventory_repository`, `get_document_store`). Explicit overrides: `RAG_QA_PROVIDER=rag_inventory.api_adapter:get_qa_pipeline`, `RAG_DOCUMENT_PROVIDER=rag_inventory.api_adapter:get_document_store`, `RAG_INVENTORY_PROVIDER=rag_inventory.api_adapter:get_inventory_repository`.
<!-- LANGMIND-RAG-SECTION-END -->


## Backend API

`api/inventory_api/` contains the FastAPI backend. Start it with:

```bash
pip install -r api/requirements.txt
uvicorn inventory_api.main:app --app-dir api --host 127.0.0.1 --port 8000
```

`GET /health` checks that the service is running. Interactive API documentation is available at `/docs`. Endpoints other than the health check require an API key in the `X-API-Key` header. `api/README.md` describes the endpoints and configuration.

Run the backend tests with `(cd api && pytest -q)`. This is a proof of concept, so some tests may still fail.

## Datasets

`data/synthetic/` contains synthetic evaluation questions, dataset metadata, the evaluation data generator, and `validate_datasets.py`. Check the datasets with `python3 data/synthetic/validate_datasets.py`.

## Docker, CI, and deployment

- `Dockerfile` and `docker-compose.yml` build and run the backend API in a container on port 8000.
- `.github/workflows/ci.yml` runs linting, tests, and dataset validation, then builds the Docker image without pushing it to a registry.
- `deploy/` contains deployment notes and example hosting templates. Nothing in it deploys automatically.
- `.env.example` lists the environment variables. Keep real keys in `.env`, which is excluded from Git.
