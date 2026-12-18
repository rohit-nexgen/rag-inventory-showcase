# RAG Inventory Showcase - Evaluation Summary

> **SYNTHETIC DATA - generated for demo purposes, not real inventory**

- Generated: 2026-12-18T11:42:50-05:00 (local time)
- Data: SYNTHETIC DATA - generated for demo purposes, not real inventory (5200 items, 5203 indexed documents)
- Answer model: local deterministic extractive model (not an LLM)
- Splits (items): {'train': 3057, 'dev': 1092, 'test': 1051}
- Tuning: hybrid alpha = 0.5 (selected on dev split only); dev questions: 80
- Evaluation questions (held-out test): 199; overlap with dev questions: 0 (distinct normalized texts; dev questions: 80; duplicates within dev: 0, within test: 0)

## Retrieval (held-out test questions)

| mode | hit@1 | hit@5 | recall@5 | MRR |
|---|---|---|---|---|
| hybrid | 0.988 | 1.000 | 0.934 | 0.992 |
| vector | 0.988 | 1.000 | 0.934 | 0.994 |
| keyword | 0.444 | 1.000 | 0.934 | 0.584 |

## Answer checks (held-out test questions)

- Answerable questions: 169; unanswerable questions: 30
- Expected facts present: 1.000
- Answerable answers with a citation: 1.000
- Citations refer to retrieved items: 1.000
- Citations point to relevant sources: 1.000
- Answerable pass rate: 1.000
- Unanswerable correctly refused: 1.000
- Pass rate by type: document=1.000, item_lookup=1.000, list=1.000, unanswerable=1.000

## Sorting / categorization (held-out test items)

- keyword_rules: accuracy 1.000, macro F1 1.000
- tfidf_logreg: accuracy 1.000, macro F1 1.000
- langchain_sort_chain: accuracy 1.000, macro F1 1.000
- Leakage check: train/test overlap 0, dev/test overlap 0

Automated sorting of all items by predicted category:

- Breakroom: 520
- Cleaning Supplies: 520
- Electronics: 520
- Furniture: 520
- Lighting: 520
- Networking: 520
- Office Supplies: 520
- Packaging: 520
- Safety Equipment: 520
- Tools: 520

Note: the offline answer model is a deterministic extractive template model, not an LLM. Metrics describe this offline demo configuration.
