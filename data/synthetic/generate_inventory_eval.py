#!/usr/bin/env python3
"""Build SYNTHETIC evaluation questions (with expected answers) for rag-inventory-showcase
from the catalog the RAG app actually loads.

The catalog is LangMind's bundled synthetic inventory:
    rag_inventory/data/synthetic_inventory_5200.csv
(first line is a "# SYNTHETIC DATA ..." comment, which is skipped, exactly as
rag_inventory/data.py:load_inventory_csv does). This script only READS that file and never
writes a catalog of its own, so there is a single catalog.

Expected answers are computed programmatically from the loaded rows. Output goes to
<project>/data/synthetic/ and existing files are never overwritten unless --force is passed.

Usage:
    python generate_inventory_eval.py [--catalog PATH] [--out DIR] [--seed 20261218] [--force]
"""
from pathlib import Path
import argparse, csv, hashlib, json, os, random
from collections import Counter

PROJECT = str(Path(__file__).resolve().parents[2])
DEFAULT_CATALOG = PROJECT + "/rag_inventory/data/synthetic_inventory_5200.csv"
DEFAULT_OUT = PROJECT + "/data/synthetic"
SEED = 20261218

def load_catalog(path):
    """Mirror rag_inventory/data.py: skip '#' comment lines, read CSV."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        lines = [ln for ln in fh if not ln.lstrip().startswith("#")]
    rows = list(csv.DictReader(lines))
    out = []
    for r in rows:
        out.append({
            "item_id": r["item_id"].strip(), "name": r["name"].strip(), "description": r["description"].strip(),
            "category": r["category"].strip(), "supplier": r["supplier"].strip(),
            "quantity": int(float(r["quantity"])), "reorder_level": int(float(r["reorder_level"])),
            "unit_price": float(r["unit_price"]), "warehouse": r["warehouse"].strip(),
            "stock_status": r["stock_status"].strip(), "data_source": r["data_source"].strip(),
        })
    return out

def f2(x): return f"{x:.2f}"

def build_questions(items, seed):
    rng = random.Random(seed)
    qs = []
    def add(qtype, question, answer, atype, ids, note=""):
        ids = sorted(set(ids))
        qs.append({"question_id": f"Q-{len(qs)+1:03d}", "question_type": qtype, "question": question,
                   "expected_answer": answer, "answer_type": atype, "supporting_item_ids": ids,
                   "supporting_item_count": len(ids), "derivation_note": note, "is_synthetic": "true"})

    by_id = {it["item_id"]: it for it in items}
    ids = sorted(by_id)
    cats = sorted({it["category"] for it in items})
    sups = sorted({it["supplier"] for it in items})
    whs = sorted({it["warehouse"] for it in items})
    counts = Counter(it["category"] for it in items)

    # ---- lookup (8)
    for iid in rng.sample(ids, 3):
        it = by_id[iid]
        add("lookup", f"What is the unit price of item {iid}?", f2(it["unit_price"]), "currency_usd", [iid],
            "unit_price of the row with this item_id")
    for iid in rng.sample(ids, 2):
        it = by_id[iid]
        add("lookup", f"Which supplier provides item {iid} ({it['name']})?", it["supplier"], "string", [iid],
            "supplier of the row with this item_id")
    for iid in rng.sample(ids, 2):
        it = by_id[iid]
        add("lookup", f"What is the stock quantity and stock status of item {iid}?",
            {"quantity": it["quantity"], "stock_status": it["stock_status"]}, "object", [iid],
            "quantity and stock_status of the row with this item_id")
    iid = rng.choice(ids); it = by_id[iid]
    add("lookup", f"In which warehouse is item {iid} stored?", it["warehouse"], "string", [iid],
        "warehouse of the row with this item_id")

    # ---- filtering (10)
    for _ in range(3):
        cat, wh = rng.choice(cats), rng.choice(whs)
        m = [it for it in items if it["category"] == cat and it["warehouse"] == wh and it["stock_status"] == "in_stock"]
        add("filtering", f"List the item IDs of in-stock {cat} items stored in warehouse {wh}.",
            sorted(it["item_id"] for it in m), "list_item_id", [it["item_id"] for it in m],
            f"category == '{cat}' AND warehouse == '{wh}' AND stock_status == 'in_stock'")
    for _ in range(2):
        cat = rng.choice(cats)
        m = [it for it in items if it["category"] == cat and it["stock_status"] == "low_stock"]
        add("filtering", f"How many {cat} items are marked low_stock?", len(m), "integer",
            [it["item_id"] for it in m], f"category == '{cat}' AND stock_status == 'low_stock'")
    for _ in range(2):
        sup = rng.choice(sups)
        m = [it for it in items if it["supplier"] == sup and it["quantity"] <= it["reorder_level"]]
        add("filtering", f"How many items from {sup} have a quantity at or below their reorder level?",
            len(m), "integer", [it["item_id"] for it in m],
            f"supplier == '{sup}' AND quantity <= reorder_level")
    m = [it for it in items if it["stock_status"] == "out_of_stock"]
    add("filtering", "How many items are out of stock?", len(m), "integer", [it["item_id"] for it in m],
        "stock_status == 'out_of_stock'")
    cat, thr = rng.choice(cats), 200
    m = [it for it in items if it["category"] == cat and it["unit_price"] > thr]
    add("filtering", f"List the item IDs of {cat} items priced above " + chr(36) + f"{thr}.",
        sorted(it["item_id"] for it in m), "list_item_id", [it["item_id"] for it in m],
        f"category == '{cat}' AND unit_price > {thr}")
    wh = rng.choice(whs)
    m = [it for it in items if it["warehouse"] == wh and it["quantity"] == 0]
    add("filtering", f"Which items in warehouse {wh} have a quantity of 0? List their item IDs.",
        sorted(it["item_id"] for it in m), "list_item_id", [it["item_id"] for it in m],
        f"warehouse == '{wh}' AND quantity == 0")

    # ---- category counts (7)
    add("category_count", "How many items are in the inventory in total?", len(items), "integer", [],
        "count of all rows; supporting IDs omitted because the answer covers the whole catalog")
    add("category_count", "How many items are in each category?", dict(sorted(counts.items())), "object", [],
        "group by category, count; supporting IDs omitted (whole catalog)")
    for cat in rng.sample(cats, 3):
        m = [it for it in items if it["category"] == cat]
        add("category_count", f"How many items are in the {cat} category?", len(m), "integer",
            [it["item_id"] for it in m], f"count where category == '{cat}'")
    wh = rng.choice(whs)
    wc = Counter(it["category"] for it in items if it["warehouse"] == wh)
    add("category_count", f"How many items are in each category in warehouse {wh}?", dict(sorted(wc.items())),
        "object", [it["item_id"] for it in items if it["warehouse"] == wh],
        f"warehouse == '{wh}', group by category, count")
    low = Counter(it["category"] for it in items if it["stock_status"] in ("low_stock", "out_of_stock"))
    for c in cats: low.setdefault(c, 0)
    top = max(low.values())
    ties = sorted(c for c in low if low[c] == top)
    add("category_count", "Which category has the most items that are low_stock or out_of_stock, and how many?",
        {"categories": ties, "count": top, "counts_by_category": dict(sorted(low.items()))}, "object",
        [it["item_id"] for it in items if it["category"] in ties and it["stock_status"] in ("low_stock", "out_of_stock")],
        "count where stock_status in ('low_stock','out_of_stock') group by category, argmax; ties listed")

    # ---- comparison (7)
    for _ in range(2):
        a, b = rng.sample(ids, 2)
        ia, ib = by_id[a], by_id[b]
        if ia["unit_price"] == ib["unit_price"]:
            ans, sup_ids = "equal", [a, b]
        else:
            w = ia if ia["unit_price"] > ib["unit_price"] else ib
            ans, sup_ids = w["item_id"], [w["item_id"]]
        add("comparison", f"Which is more expensive, item {a} or item {b}?", ans, "item_id_or_equal", sup_ids,
            "compare unit_price; supporting ID is the more expensive item (both if tied)")
    for _ in range(2):
        cat = rng.choice(cats)
        m = [it for it in items if it["category"] == cat]
        mx = max(it["unit_price"] for it in m)
        w = [it for it in m if it["unit_price"] == mx]
        add("comparison", f"What is the most expensive item in the {cat} category?",
            {"item_id": sorted(it["item_id"] for it in w), "unit_price": f2(mx)}, "object",
            [it["item_id"] for it in w], f"max unit_price where category == '{cat}'")
    c1, c2 = rng.sample(cats, 2)
    avg = {c: sum(it["unit_price"] for it in items if it["category"] == c) / counts[c] for c in (c1, c2)}
    w = c1 if avg[c1] > avg[c2] else c2
    add("comparison", f"Which category has the higher average unit price, {c1} or {c2}?",
        {"category": w, "average_unit_price": {c1: f2(avg[c1]), c2: f2(avg[c2])}}, "object",
        [it["item_id"] for it in items if it["category"] in (c1, c2)], "compare mean unit_price per category")
    s1, s2 = rng.sample(sups, 2)
    n_items = {s: sum(1 for it in items if it["supplier"] == s) for s in (s1, s2)}
    w = max(n_items, key=lambda k: n_items[k]) if n_items[s1] != n_items[s2] else "equal"
    add("comparison", f"Which supplier provides more items, {s1} or {s2}?",
        {"supplier": w, "item_counts": n_items}, "object",
        [it["item_id"] for it in items if it["supplier"] in (s1, s2)], "compare item counts per supplier")
    wq = Counter()
    for it in items: wq[it["warehouse"]] += it["quantity"]
    w = max(sorted(wq), key=lambda k: wq[k])
    add("comparison", "Which warehouse holds the most units in stock?",
        {"warehouse": w, "total_units": wq[w], "units_by_warehouse": dict(sorted(wq.items()))}, "object", [],
        "sum quantity by warehouse, argmax; supporting IDs omitted (whole catalog)")

    # ---- aggregation (8)
    add("aggregation", "What is the total retail inventory value (unit price times quantity) of the whole inventory?",
        f2(sum(it["unit_price"] * it["quantity"] for it in items)), "currency_usd", [],
        "sum(unit_price * quantity); supporting IDs omitted (whole catalog)")
    for cat in rng.sample(cats, 2):
        m = [it for it in items if it["category"] == cat]
        add("aggregation", f"What is the total inventory value (unit price times quantity) of the {cat} category?",
            f2(sum(it["unit_price"] * it["quantity"] for it in m)), "currency_usd",
            [it["item_id"] for it in m], f"sum(unit_price * quantity) where category == '{cat}'")
    cat = rng.choice(cats)
    m = [it for it in items if it["category"] == cat]
    add("aggregation", f"What is the average unit price of items in the {cat} category?",
        f2(sum(it["unit_price"] for it in m) / len(m)), "currency_usd", [it["item_id"] for it in m],
        f"mean(unit_price) where category == '{cat}'")
    wh = rng.choice(whs)
    m = [it for it in items if it["warehouse"] == wh]
    add("aggregation", f"How many units in total are stocked in warehouse {wh}?", sum(it["quantity"] for it in m),
        "integer", [it["item_id"] for it in m], f"sum(quantity) where warehouse == '{wh}'")
    sup = rng.choice(sups)
    m = [it for it in items if it["supplier"] == sup]
    add("aggregation", f"How many distinct categories does {sup} supply items in?",
        len({it["category"] for it in m}), "integer", [it["item_id"] for it in m],
        f"count distinct category where supplier == '{sup}'")
    st = Counter(it["stock_status"] for it in items)
    add("aggregation", "How many items are there for each stock status?", dict(sorted(st.items())), "object", [],
        "group by stock_status, count; supporting IDs omitted (whole catalog)")
    cat = rng.choice(cats)
    m = [it for it in items if it["category"] == cat]
    add("aggregation", f"What is the total quantity of {cat} items across all warehouses?",
        sum(it["quantity"] for it in m), "integer", [it["item_id"] for it in m],
        f"sum(quantity) where category == '{cat}'")
    return qs

# Document-intelligence questions over LangMind's synthetic documents (read only).
# Each expected answer is verified to appear verbatim in the source document.
DOC_QUESTIONS = [
    ("synthetic_reorder_policy.md", "According to the reorder policy, within how many business days should low stock items be reordered?", "3 business days"),
    ("synthetic_reorder_policy.md", "According to the reorder policy, within how many business days should out of stock items be reordered?", "1 business day"),
    ("synthetic_reorder_policy.md", "According to the reorder policy, what is the default reorder quantity?", "twice the reorder_level"),
    ("synthetic_reorder_policy.md", "On which day do warehouse managers review the low_stock report?", "Monday morning"),
    ("synthetic_supplier_terms.md", "What is the standard supplier lead time for domestic orders?", "7 calendar days"),
    ("synthetic_supplier_terms.md", "Within how many days of delivery are returns of unopened goods accepted?", "30 days"),
    ("synthetic_supplier_terms.md", "Within how many hours of delivery must damaged goods be reported?", "48 hours"),
    ("synthetic_supplier_terms.md", "What discount do bulk orders above 200 units receive?", "5 percent"),
    ("synthetic_warehouse_guide.md", "Which four warehouses store the inventory?", "WH-North, WH-South, WH-East and WH-West"),
    ("synthetic_warehouse_guide.md", "Where are fragile Electronics and Lighting items kept?", "padded shelving"),
]

def build_doc_questions(docs_dir):
    out = []
    for i, (fname, q, ans) in enumerate(DOC_QUESTIONS, 1):
        path = os.path.join(docs_dir, fname)
        text = open(path, encoding="utf-8").read()
        if ans not in text:
            raise SystemExit(f"Expected answer {ans!r} not found verbatim in {path}")
        out.append({"question_id": f"DQ-{i:03d}", "question_type": "document_extraction", "question": q,
                    "expected_answer": ans, "source_document": "rag_inventory/data/synthetic_documents/" + fname, "supporting_item_ids": [],
                    "is_synthetic": "true"})
    return out

def guard(p, force):
    if os.path.exists(p) and not force:
        raise SystemExit(f"Refusing to overwrite existing file: {p} (use --force)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default=DEFAULT_CATALOG)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    items = load_catalog(a.catalog)
    qs = build_questions(items, a.seed)
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, "eval_questions.jsonl"); guard(p, a.force)
    with open(p, "w") as f:
        for q in qs: f.write(json.dumps(q) + "\n")
    p = os.path.join(a.out, "eval_questions.csv"); guard(p, a.force)
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "question_type", "question", "expected_answer_json", "answer_type",
                    "supporting_item_ids", "supporting_item_count", "derivation_note", "is_synthetic"])
        for q in qs:
            w.writerow([q["question_id"], q["question_type"], q["question"], json.dumps(q["expected_answer"]),
                        q["answer_type"], " ".join(q["supporting_item_ids"]), q["supporting_item_count"],
                        q["derivation_note"], "true"])
    docs_dir = os.path.join(os.path.dirname(os.path.abspath(a.catalog)), "synthetic_documents")
    doc_qs = build_doc_questions(docs_dir)
    p = os.path.join(a.out, "eval_document_questions.jsonl"); guard(p, a.force)
    with open(p, "w") as f:
        for q in doc_qs: f.write(json.dumps(q) + "\n")
    meta_docs = len(doc_qs)
    meta = {"dataset": "rag-inventory-showcase synthetic evaluation questions", "is_synthetic": True,
            "seed": a.seed, "catalog_path": os.path.relpath(os.path.abspath(a.catalog), PROJECT),
            "catalog_sha256": hashlib.sha256(open(a.catalog, "rb").read()).hexdigest(),
            "catalog_rows": len(items), "catalog_columns": list(items[0].keys()),
            "eval_questions": len(qs), "question_types": dict(Counter(q["question_type"] for q in qs)),
            "document_questions": meta_docs}
    p = os.path.join(a.out, "dataset_metadata.json"); guard(p, a.force)
    json.dump(meta, open(p, "w"), indent=2)
    print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
