"""Evaluation harness: retrieval metrics, answer checks, sorting accuracy, and tuning without leakage.

Splits (stable hash of item_id, see sorting.split_items):
* train: fits the TF-IDF + logistic regression sorter.
* dev:   tunes the sorter hyperparameter C and the hybrid retrieval weight alpha.
* test:  held out; used ONLY for the final reported metrics.

The labeled question sets are synthetic and generated deterministically from the
inventory items in the corresponding split (dev questions from dev items, test
questions from test items), so tuning questions never overlap evaluation questions.
"""
from __future__ import annotations

import json
import platform
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from . import SYNTHETIC_LABEL
from .chains import extract_citations
from .llm import NOT_IN_CONTEXT
from .pipeline import InventoryRAGPipeline
from .retrieval import HybridRetriever
from .sorting import (
    KeywordRuleSorter, TfidfLogRegSorter, accuracy, item_text_for_sorting, macro_f1, sort_inventory,
)

REPORT_DIR = Path(__file__).resolve().parent / "reports"
KS = (1, 3, 5)

DOC_QUESTIONS = [
    # (question, expected fact substring, relevant document filename)
    ("What is the standard supplier lead time?", "7 calendar days", "synthetic_supplier_terms.md"),
    ("When are returns of unopened goods accepted?", "30 days", "synthetic_supplier_terms.md"),
    ("How soon must damaged goods be reported?", "48 hours", "synthetic_supplier_terms.md"),
    ("What discount do bulk orders above 200 units receive?", "5 percent", "synthetic_supplier_terms.md"),
    ("How quickly should low stock items be reordered?", "3 business days", "synthetic_reorder_policy.md"),
    ("How quickly should out of stock items be reordered?", "1 business day", "synthetic_reorder_policy.md"),
    ("When do warehouse managers review the low stock report?", "Monday", "synthetic_reorder_policy.md"),
    ("Which warehouses store the inventory?", "WH-North", "synthetic_warehouse_guide.md"),
    ("Where are fragile Electronics and Lighting items kept?", "padded shelving", "synthetic_warehouse_guide.md"),
]
DOC_DEV_IDX = {2, 6}  # used only for tuning; the rest are evaluation questions

# Unanswerable templates. Each template contains {tag}, a split-specific marker, so dev and test
# unanswerable questions can never share normalized text. Templates use {iid}, {name}, {supplier}, {n}.
UNANSWERABLE_TEMPLATES = {
    "dev": [
        "What is the warranty period for item {iid}? (dev {n})",
        "What is the weight of {name}? (dev {n})",
        "What is the price of Quantum Flux Capacitor Deluxe dev-{n}?",
        "What is the country of origin of {name}? (dev {n})",
        "Who is the CEO of {supplier}? (dev {n})",
        "What is the capital of France? (dev {n})",
    ],
    "test": [
        "What is the warranty period for item {iid}? (held-out {n})",
        "What is the weight of {name}? (held-out {n})",
        "What is the price of Quantum Flux Capacitor Deluxe test-{n}?",
        "What is the country of origin of {name}? (held-out {n})",
        "Who is the CEO of {supplier}? (held-out {n})",
        "What is the capital of France? (held-out {n})",
    ],
}


# ------------------------------------------------------------------ question generation
def _price_str(p: float) -> str:
    return "$" + format(p, ".2f")


def make_item_questions(items, rng: random.Random, synthetic: bool) -> list[dict[str, Any]]:
    qs: list[dict[str, Any]] = []
    for it in items:
        kind = rng.choice(["price_by_id", "supplier_by_name", "stock_by_id", "warehouse_by_name", "category_by_id"])
        if kind == "price_by_id":
            q, fact = f"What is the unit price of {it.item_id}?", _price_str(it.unit_price)
        elif kind == "supplier_by_name":
            q, fact = f"Which supplier supplies the {it.name}?", it.supplier
        elif kind == "stock_by_id":
            q, fact = f"What is the stock status of {it.item_id}?", it.stock_status.replace("_", " ")
        elif kind == "warehouse_by_name":
            q, fact = f"Which warehouse stores the {it.name}?", it.warehouse
        else:
            q, fact = f"What category is {it.item_id}?", it.category
        qs.append({"id": f"{kind}:{it.item_id}", "type": "item_lookup", "question": q,
                   "relevant_ids": [it.item_id], "expected_facts": [fact], "answerable": True,
                   "synthetic": synthetic})
    return qs


def _product_type(name: str) -> str:
    return re.sub(r"^\S+\s+", "", name).rsplit(" ", 2)[0]


def make_list_questions(items, rng: random.Random, n: int, synthetic: bool, split: str = "test",
                        all_items=None) -> list[dict[str, Any]]:
    """'List <product type>' questions; relevant = all inventory items whose name contains the product type.
    Product types are partitioned between dev and test by a stable hash so the two sets never share a question."""
    import hashlib
    products = sorted({_product_type(it.name) for it in items if it.name})
    products = [p for p in products if p and
                (int(hashlib.sha256(p.lower().encode()).hexdigest()[:8], 16) % 2 == 0) == (split == "dev")]
    rng.shuffle(products)
    relevance_pool = all_items if all_items is not None else items
    qs = []
    for prod in products[:n]:
        rel = [it.item_id for it in relevance_pool if prod.lower() in it.name.lower()]
        if not rel:
            continue
        qs.append({"id": f"list:{prod}", "type": "list", "question": f"List {prod.lower()} items",
                   "relevant_ids": rel, "expected_facts": [], "answerable": True,
                   "check_listed_items_relevant": True, "synthetic": synthetic})
    return qs


def make_doc_questions(pipeline: InventoryRAGPipeline, dev: bool) -> list[dict[str, Any]]:
    filenames = {fname for fname, _ in pipeline.documents}
    qs = []
    for i, (q, fact, fname) in enumerate(DOC_QUESTIONS):
        if (i in DOC_DEV_IDX) != dev or fname not in filenames:
            continue
        rel = [d.metadata["source_id"] for d in pipeline.retriever.documents
               if d.metadata.get("filename") == fname]
        qs.append({"id": f"doc:{i}", "type": "document", "question": q, "relevant_ids": rel,
                   "expected_facts": [fact], "answerable": True,
                   "synthetic": "synthetic" in fname.lower()})
    return qs


def normalize_question(text: str) -> str:
    """Lowercase and collapse whitespace; used for duplicate and leakage checks."""
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def dedupe_questions(questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop later questions whose normalized text was already seen (keeps first occurrence)."""
    seen: set[str] = set()
    out = []
    for q in questions:
        key = normalize_question(q["question"])
        if key in seen:
            continue
        seen.add(key)
        out.append(q)
    return out


def make_unanswerable(items, rng: random.Random, n: int, synthetic: bool, tag: str = "test") -> list[dict[str, Any]]:
    templates = UNANSWERABLE_TEMPLATES.get(tag, UNANSWERABLE_TEMPLATES["test"])
    qs = []
    attempts = 0
    j = 0
    while len(qs) < n and attempts < 50 * max(n, 1):
        attempts += 1
        it = rng.choice(items)
        t = templates[j % len(templates)]
        q = t.format(iid=it.item_id, name=it.name, supplier=it.supplier, n=j)
        j += 1
        qs.append({"id": f"unanswerable:{tag}:{len(qs)}", "type": "unanswerable", "question": q,
                   "relevant_ids": [], "expected_facts": [], "answerable": False, "synthetic": synthetic})
        qs = dedupe_questions(qs)
    return qs


def build_question_set(pipeline: InventoryRAGPipeline, split: str, n_items: int, n_list: int, n_unans: int,
                       seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pool = [it for it in pipeline.splits[split]]
    rng.shuffle(pool)
    syn = pipeline.synthetic
    qs = make_item_questions(pool[:n_items], rng, syn)
    qs += make_list_questions(pool, rng, n_list, syn, split=split, all_items=pipeline.items)
    qs += make_doc_questions(pipeline, dev=(split == "dev"))
    qs += make_unanswerable(pool, rng, n_unans, syn, tag=split)
    return dedupe_questions(qs)


# ------------------------------------------------------------------ retrieval metrics
def retrieval_metrics(pipeline: InventoryRAGPipeline, questions: list[dict[str, Any]], k: int = 5,
                      mode: str = "hybrid", alpha: float | None = None) -> dict[str, float]:
    retr = pipeline.retriever
    old = retr.alpha
    if alpha is not None:
        retr.alpha = alpha
    try:
        hits = {kk: 0 for kk in KS}
        recalls = {kk: 0.0 for kk in KS}
        mrr = 0.0
        n = 0
        for q in questions:
            rel = set(q["relevant_ids"])
            if not rel:
                continue
            n += 1
            ids = [r.source_id for r in retr.search(q["question"], k=max(max(KS), k), mode=mode)]
            exact = pipeline.exact_id_lookup(q["question"])
            if exact is not None and mode == "hybrid":
                ids = [exact.source_id] + [i for i in ids if i != exact.source_id]
            for kk in KS:
                top = ids[:kk]
                hits[kk] += int(any(i in rel for i in top))
                recalls[kk] += len(rel & set(top)) / len(rel)
            rr = 0.0
            for rank, i in enumerate(ids, start=1):
                if i in rel:
                    rr = 1.0 / rank
                    break
            mrr += rr
    finally:
        retr.alpha = old
    n = n or 1
    out = {f"hit_rate@{kk}": hits[kk] / n for kk in KS}
    out.update({f"recall@{kk}": recalls[kk] / n for kk in KS})
    out["mrr"] = mrr / n
    out["n_questions"] = n
    return out


def tune_alpha(pipeline: InventoryRAGPipeline, dev_questions: list[dict[str, Any]],
               grid=(0.0, 0.25, 0.5, 0.75, 1.0)) -> tuple[float, dict[str, dict[str, float]]]:
    scores = {}
    for a in grid:
        scores[str(a)] = retrieval_metrics(pipeline, dev_questions, alpha=a)
    best = max(grid, key=lambda a: (scores[str(a)]["mrr"], scores[str(a)]["recall@5"], -abs(a - 0.5)))
    return best, scores


# ------------------------------------------------------------------ answer checks
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def check_answers(pipeline: InventoryRAGPipeline, questions: list[dict[str, Any]], k: int = 5) -> dict[str, Any]:
    rows = []
    for q in questions:
        resp = pipeline.ask(q["question"], k=k)
        retrieved_ids = [r.source_id for r in resp.retrieved]
        cites = resp.citations
        refused = _norm(NOT_IN_CONTEXT) in _norm(resp.answer)
        row: dict[str, Any] = {
            "id": q["id"], "type": q["type"], "question": q["question"], "answer": resp.answer,
            "citations": cites, "retrieved_ids": retrieved_ids,
            "citations_in_retrieved": all(c in retrieved_ids for c in cites),
        }
        if q["answerable"]:
            row["facts_present"] = all(_norm(f) in _norm(resp.answer) for f in q["expected_facts"])
            row["has_citation"] = bool(cites)
            row["citation_relevant"] = bool(cites) and (
                all(c in set(q["relevant_ids"]) for c in cites) if q["relevant_ids"] else True)
            row["not_refused"] = not refused
            if q.get("check_listed_items_relevant"):
                row["cited_items_relevant"] = bool(cites) and all(c in set(q["relevant_ids"]) for c in cites)
            row["passed"] = (row["facts_present"] and row["has_citation"] and row["citations_in_retrieved"]
                             and row["citation_relevant"] and row["not_refused"])
        else:
            row["correctly_refused"] = refused
            row["no_citations"] = not cites
            row["passed"] = refused and not cites
        rows.append(row)

    def rate(subset, key):
        vals = [r[key] for r in subset if key in r]
        return (sum(vals) / len(vals)) if vals else None

    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unans = [r for r in rows if r["type"] == "unanswerable"]
    summary = {
        "n_answerable": len(answerable),
        "n_unanswerable": len(unans),
        "expected_facts_present_rate": rate(answerable, "facts_present"),
        "answer_has_citation_rate": rate(answerable, "has_citation"),
        "citations_refer_to_retrieved_rate": rate(rows, "citations_in_retrieved"),
        "citations_relevant_rate": rate(answerable, "citation_relevant"),
        "answerable_pass_rate": rate(answerable, "passed"),
        "unanswerable_refusal_rate": rate(unans, "correctly_refused"),
        "by_type_pass_rate": {
            t: rate([r for r in rows if r["type"] == t], "passed") for t in sorted({r["type"] for r in rows})
        },
    }
    return {"summary": summary, "rows": rows}


# ------------------------------------------------------------------ sorting evaluation
def evaluate_sorting(pipeline: InventoryRAGPipeline) -> dict[str, Any]:
    test = [it for it in pipeline.splits["test"] if it.category]
    if not test:
        return {"note": "no category labels in test split"}
    texts = [item_text_for_sorting(it) for it in test]
    y = [it.category for it in test]
    train_ids = {it.item_id for it in pipeline.splits["train"]}
    dev_ids = {it.item_id for it in pipeline.splits["dev"]}
    test_ids = {it.item_id for it in test}
    result: dict[str, Any] = {
        "test_size": len(test),
        "leakage_check": {
            "train_test_overlap": len(train_ids & test_ids),
            "dev_test_overlap": len(dev_ids & test_ids),
        },
        "sorter_info": pipeline.sorter_info,
    }
    kw = KeywordRuleSorter()
    kw_pred = kw.predict(texts)
    result["keyword_rules"] = {"accuracy": accuracy(y, kw_pred), "macro_f1": macro_f1(y, kw_pred)}
    pred = pipeline.sorter.predict(texts)
    result["tfidf_logreg"] = {"accuracy": accuracy(y, pred), "macro_f1": macro_f1(y, pred)}
    # Sorting through the LangChain categorization chain (prompt | local model | parser).
    chain_pred = [pipeline.categorize(t) for t in texts]
    result["langchain_sort_chain"] = {"accuracy": accuracy(y, chain_pred), "macro_f1": macro_f1(y, chain_pred),
                                      "provider": pipeline.provider}
    groups = sort_inventory(pipeline.items, pipeline.sorter)
    result["sorted_inventory_counts_all_items"] = {c: len(v) for c, v in groups.items()}
    # Agreement of predicted groups with existing labels across the whole inventory (descriptive only).
    agree = sum(1 for it, p in zip(pipeline.items, pipeline.sorter.predict(
        [item_text_for_sorting(i) for i in pipeline.items])) if it.category == p)
    result["whole_inventory_label_agreement_note"] = (
        "includes train/dev items, so it is descriptive, not a held-out metric")
    result["whole_inventory_label_agreement"] = agree / len(pipeline.items) if pipeline.items else None
    return result


# ------------------------------------------------------------------ full run
def run_evaluation(pipeline: InventoryRAGPipeline | None = None, report_dir: Path = REPORT_DIR,
                   k: int = 5, n_dev_items: int = 60, n_test_items: int = 150, write: bool = True) -> dict[str, Any]:
    pipeline = pipeline or InventoryRAGPipeline.from_csv()
    dev_q = build_question_set(pipeline, "dev", n_dev_items, 6, 12, seed=101)
    test_q = build_question_set(pipeline, "test", n_test_items, 12, 30, seed=202)
    # Leakage guard: held-out test questions must not share normalized text with dev (tuning) questions.
    # Only test questions are dropped; tuning never sees test questions.
    dev_keys = {normalize_question(q["question"]) for q in dev_q}
    leaked = [q for q in test_q if normalize_question(q["question"]) in dev_keys]
    test_q = [q for q in test_q if normalize_question(q["question"]) not in dev_keys]

    best_alpha, alpha_scores = tune_alpha(pipeline, [q for q in dev_q if q["relevant_ids"]])
    pipeline.retriever.alpha = best_alpha

    report: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_label": pipeline.data_label(),
        "synthetic_data": pipeline.synthetic,
        "source_path": str(getattr(pipeline, "source_path", "")),
        "inventory_items": len(pipeline.items),
        "indexed_documents": len(pipeline.retriever.documents),
        "provider": pipeline.provider,
        "answer_model": "local deterministic extractive model (not an LLM)" if pipeline.provider == "local"
                        else pipeline.provider,
        "python": platform.python_version(),
        "splits": {s: len(v) for s, v in pipeline.splits.items()},
        "tuning": {
            "tuned_on": "dev split only",
            "hybrid_alpha_selected": best_alpha,
            "hybrid_alpha_dev_scores": alpha_scores,
            "dev_questions": len(dev_q),
        },
        "evaluation_questions": len(test_q),
        "question_overlap_dev_test": len({normalize_question(q["question"]) for q in dev_q}
                                         & {normalize_question(q["question"]) for q in test_q}),
        "question_overlap_definition": "distinct normalized question texts (lowercase, whitespace collapsed) shared by dev and test",
        "test_questions_removed_by_leakage_guard": len(leaked),
        "dev_questions": len(dev_q),
        "duplicate_questions_within_dev": len(dev_q) - len({normalize_question(q["question"]) for q in dev_q}),
        "duplicate_questions_within_test": len(test_q) - len({normalize_question(q["question"]) for q in test_q}),
        "retrieval_test": {
            mode: retrieval_metrics(pipeline, test_q, k=k, mode=mode) for mode in ("hybrid", "vector", "keyword")
        },
        "answers_test": check_answers(pipeline, test_q, k=k),
        "sorting_test": evaluate_sorting(pipeline),
    }
    if write:
        report_dir = Path(report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        with (report_dir / "evaluation_questions_test_synthetic.jsonl").open("w", encoding="utf-8") as fh:
            for q in test_q:
                fh.write(json.dumps(q) + "\n")
        with (report_dir / "evaluation_questions_dev_synthetic.jsonl").open("w", encoding="utf-8") as fh:
            for q in dev_q:
                fh.write(json.dumps(q) + "\n")
        (report_dir / "evaluation_summary.md").write_text(render_summary(report), encoding="utf-8")
    return report


def _f(x) -> str:
    return "n/a" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def render_summary(rep: dict[str, Any]) -> str:
    L = ["# RAG Inventory Showcase - Evaluation Summary", ""]
    if rep["synthetic_data"]:
        L += [f"> **{SYNTHETIC_LABEL}**", ""]
    L += [f"- Generated: {rep['generated_at']} (local time)",
          f"- Data: {rep['data_label']} ({rep['inventory_items']} items, {rep['indexed_documents']} indexed documents)",
          f"- Answer model: {rep['answer_model']}",
          f"- Splits (items): {rep['splits']}",
          f"- Tuning: hybrid alpha = {rep['tuning']['hybrid_alpha_selected']} (selected on dev split only); "
          f"dev questions: {rep['tuning']['dev_questions']}",
          f"- Evaluation questions (held-out test): {rep['evaluation_questions']}; "
          f"overlap with dev questions: {rep['question_overlap_dev_test']} "
          f"(distinct normalized texts; dev questions: {rep.get('dev_questions', 'n/a')}; "
          f"duplicates within dev: {rep.get('duplicate_questions_within_dev', 'n/a')}, "
          f"within test: {rep.get('duplicate_questions_within_test', 'n/a')})",
          "", "## Retrieval (held-out test questions)", "",
          "| mode | hit@1 | hit@5 | recall@5 | MRR |", "|---|---|---|---|---|"]
    for mode, m in rep["retrieval_test"].items():
        L.append(f"| {mode} | {_f(m['hit_rate@1'])} | {_f(m['hit_rate@5'])} | {_f(m['recall@5'])} | {_f(m['mrr'])} |")
    a = rep["answers_test"]["summary"]
    L += ["", "## Answer checks (held-out test questions)", "",
          f"- Answerable questions: {a['n_answerable']}; unanswerable questions: {a['n_unanswerable']}",
          f"- Expected facts present: {_f(a['expected_facts_present_rate'])}",
          f"- Answerable answers with a citation: {_f(a['answer_has_citation_rate'])}",
          f"- Citations refer to retrieved items: {_f(a['citations_refer_to_retrieved_rate'])}",
          f"- Citations point to relevant sources: {_f(a['citations_relevant_rate'])}",
          f"- Answerable pass rate: {_f(a['answerable_pass_rate'])}",
          f"- Unanswerable correctly refused: {_f(a['unanswerable_refusal_rate'])}",
          f"- Pass rate by type: " + ", ".join(f"{t}={_f(v)}" for t, v in a["by_type_pass_rate"].items()),
          "", "## Sorting / categorization (held-out test items)", ""]
    s = rep["sorting_test"]
    for key in ("keyword_rules", "tfidf_logreg", "langchain_sort_chain"):
        if key in s:
            L.append(f"- {key}: accuracy {_f(s[key]['accuracy'])}, macro F1 {_f(s[key]['macro_f1'])}")
    if "leakage_check" in s:
        L.append(f"- Leakage check: train/test overlap {s['leakage_check']['train_test_overlap']}, "
                 f"dev/test overlap {s['leakage_check']['dev_test_overlap']}")
    if "sorted_inventory_counts_all_items" in s:
        L += ["", "Automated sorting of all items by predicted category:", ""]
        L += [f"- {c}: {n}" for c, n in s["sorted_inventory_counts_all_items"].items()]
    L += ["", "Note: the offline answer model is a deterministic extractive template model, not an LLM. "
          "Metrics describe this offline demo configuration.", ""]
    return "\n".join(L)
