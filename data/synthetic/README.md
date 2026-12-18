# SYNTHETIC DATA CARD - rag-inventory-showcase evaluation set

**All data referenced here is SYNTHETIC.**

## Catalog
The catalog is the one the RAG app loads: `rag_inventory/data/synthetic_inventory_5200.csv`
(created by LangMind; 5,200 fictional items, first line is a `# SYNTHETIC DATA` comment that the loader skips).
This directory intentionally does **not** contain a second catalog, and `data/inventory.csv` was not created,
so `resolve_inventory_path()` keeps loading that same catalog.
Catalog sha256 at generation time is recorded in `dataset_metadata.json`.

Catalog columns: item_id, name, description, category, supplier, quantity, reorder_level, unit_price,
warehouse, stock_status, data_source (all `synthetic`). 10 categories, 8 fictional suppliers, 4 warehouses.

## Files
| File | Rows | Description |
|---|---|---|
| eval_questions.jsonl | 40 | Evaluation questions with expected answers and supporting item IDs |
| eval_questions.csv | 40 | Same content, CSV (expected answer as JSON, supporting IDs space-separated) |
| eval_document_questions.jsonl | 10 | Document-extraction questions over LangMind's synthetic documents in rag_inventory/data/synthetic_documents/ |
| dataset_metadata.json | - | Seed, catalog path and sha256, counts |
| generate_inventory_eval.py | - | Rebuilds the questions from the catalog (read-only on the catalog) |
| validate_datasets.py | - | Validation checks for this project only. Paths are relative to the script, and it uses only the standard library. Run `python3 data/synthetic/validate_datasets.py` from the repository root. |

## eval_questions schema
question_id, question_type (lookup, filtering, category_count, comparison, aggregation), question,
expected_answer (string, number, list or object), answer_type, supporting_item_ids (list),
supporting_item_count, derivation_note (the filter/aggregation used), is_synthetic.

Counts: lookup 8, filtering 10, category_count 7, comparison 7, aggregation 8.

## How expected answers were derived
Every expected answer is computed programmatically from the catalog rows by generate_inventory_eval.py
(seed 20261218). supporting_item_ids lists the catalog rows that produce the answer, so retrieval can be
scored (for example recall of supporting IDs). For questions whose answer covers the whole catalog
(total count, per-category counts, whole-inventory totals), supporting_item_ids is left empty.
Currency answers are rounded to 2 decimals. Ties are reported explicitly (for example Q-025 lists both tied categories).

Document question answers were checked to appear verbatim in their source document.
