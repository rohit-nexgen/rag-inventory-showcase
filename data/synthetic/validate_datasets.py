#!/usr/bin/env python3
"""Validate the SYNTHETIC dataset for rag-inventory-showcase (read-only).

Paths are resolved relative to this file, so the check runs from any working
directory and inside a checkout of this repository alone. Uses only the Python
standard library. Exits with status 1 if any check fails.
"""
import csv, hashlib, json, os, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # <project>/data/synthetic
PROJECT = HERE.parent.parent                    # repository root
results = []

def check(name, cond, detail=""):
    results.append((bool(cond), name, detail))

def rd(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def close(a, b, tol):
    return abs(a - b) <= tol

def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def scan_personal_data():
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    phone_re = re.compile(r"\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b")
    hits = []
    for p in HERE.rglob("*"):
        if not p.is_file() or p.suffix == ".pyc" or "__pycache__" in p.parts:
            continue
        t = p.read_text(encoding="utf-8", errors="ignore")
        for e in email_re.findall(t):
            if e.split("@")[1] not in ("example.com", "example.org", "example.net"):
                hits.append((str(p.relative_to(HERE)), e))
        for ph in phone_re.findall(t):
            if "555-01" not in ph:
                hits.append((str(p.relative_to(HERE)), ph))
    check("no non-reserved emails or phone numbers in this project's data files", not hits, f"hits={hits[:5]}")

def finish():
    for ok, name, detail in results:
        print(("PASS" if ok else "FAIL"), "-", name, ("| " + detail) if detail else "")
    passed = sum(ok for ok, *_ in results)
    print(f"\n{passed}/{len(results)} checks passed")
    sys.exit(0 if passed == len(results) else 1)

from collections import Counter

RAG = HERE
RAG_CATALOG = PROJECT / "rag_inventory" / "data" / "synthetic_inventory_5200.csv"
DOCS = PROJECT / "rag_inventory" / "data" / "synthetic_documents"

with open(RAG_CATALOG, newline="", encoding="utf-8-sig") as f:
    lines = [ln for ln in f if not ln.lstrip().startswith("#")]
cat = list(csv.DictReader(lines))
for r in cat:
    r["quantity"] = int(r["quantity"]); r["reorder_level"] = int(r["reorder_level"]); r["unit_price"] = float(r["unit_price"])
check("rag catalog rows >= 5000", len(cat) >= 5000, str(len(cat)))
check("rag catalog item_id unique", len({r["item_id"] for r in cat}) == len(cat))
check("rag catalog all rows marked synthetic", all(r["data_source"] == "synthetic" for r in cat))
meta = json.load(open(RAG / "dataset_metadata.json"))
check("rag catalog unchanged since eval generation (sha256)", sha256(RAG_CATALOG) == meta["catalog_sha256"])
check("rag catalog_path in metadata is relative", not os.path.isabs(meta["catalog_path"]), meta["catalog_path"])
check("rag no second catalog written in data/synthetic/", not any(fn.endswith(".csv") and "eval" not in fn for fn in os.listdir(RAG)), str(sorted(os.listdir(RAG))))
by_id = {r["item_id"]: r for r in cat}
qs = [json.loads(l) for l in open(RAG / "eval_questions.jsonl", encoding="utf-8")]
check("rag eval questions count", len(qs) == 40, str(len(qs)))
check("rag question types cover lookup/filtering/category_count/comparison/aggregation",
      {"lookup", "filtering", "category_count", "comparison", "aggregation"} <= {q["question_type"] for q in qs},
      str(dict(Counter(q["question_type"] for q in qs))))
bad_ids = [q["question_id"] for q in qs for i in q["supporting_item_ids"] if i not in by_id]
check("rag supporting_item_ids all exist in catalog", not bad_ids, f"bad={bad_ids[:5]}")
check("rag supporting_item_count matches list", all(q["supporting_item_count"] == len(q["supporting_item_ids"]) for q in qs))

# Independent recomputation using only the standard library.
def sel(**kw):
    return [r for r in cat if all(r[k] == v for k, v in kw.items())]

def counts(rows, key):
    return dict(sorted(Counter(r[key] for r in rows).items()))

def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)

def recompute(q):
    t, text, ids = q["question_type"], q["question"], q["supporting_item_ids"]
    m = re.search(r"item (SYN-\d+)", text)
    if t == "lookup":
        r = by_id[m.group(1)]
        if "unit price" in text: return f"{r['unit_price']:.2f}"
        if "supplier" in text: return r["supplier"]
        if "warehouse" in text: return r["warehouse"]
        return {"quantity": r["quantity"], "stock_status": r["stock_status"]}
    if t == "filtering":
        if "in-stock" in text:
            c = re.search(r"in-stock (.+) items stored in warehouse (\S+?)\.", text)
            return sorted(r["item_id"] for r in cat if r["category"] == c.group(1) and r["warehouse"] == c.group(2) and r["stock_status"] == "in_stock")
        if "low_stock" in text:
            c = re.search(r"How many (.+) items are marked", text).group(1)
            return sum(1 for r in cat if r["category"] == c and r["stock_status"] == "low_stock")
        if "reorder level" in text:
            s = re.search(r"items from (.+) have", text).group(1)
            return sum(1 for r in cat if r["supplier"] == s and r["quantity"] <= r["reorder_level"])
        if "out of stock" in text:
            return sum(1 for r in cat if r["stock_status"] == "out_of_stock")
        if "priced above" in text:
            c = re.search(r"item IDs of (.+) items priced", text).group(1)
            return sorted(r["item_id"] for r in cat if r["category"] == c and r["unit_price"] > 200)
        if "quantity of 0" in text:
            w = re.search(r"warehouse (\S+) have", text).group(1)
            return sorted(r["item_id"] for r in cat if r["warehouse"] == w and r["quantity"] == 0)
    if t == "category_count":
        if "in total" in text: return len(cat)
        if text == "How many items are in each category?": return counts(cat, "category")
        if "each category in warehouse" in text:
            w = re.search(r"warehouse (\S+)\?", text).group(1)
            return counts(sel(warehouse=w), "category")
        if "low_stock or out_of_stock" in text:
            vc = Counter(r["category"] for r in cat if r["stock_status"] in ("low_stock", "out_of_stock"))
            top = max(vc.values())
            return {"categories": sorted(k for k, v in vc.items() if v == top), "count": top}
        c = re.search(r"in the (.+) category\?", text).group(1)
        return len(sel(category=c))
    if t == "comparison":
        if "more expensive" in text:
            a, b = re.findall(r"SYN-\d+", text)
            pa, pb = by_id[a]["unit_price"], by_id[b]["unit_price"]
            return "equal" if pa == pb else (a if pa > pb else b)
        if "most expensive item" in text:
            c = re.search(r"in the (.+) category\?", text).group(1)
            sub = sel(category=c); mx = max(r["unit_price"] for r in sub)
            return {"item_id": sorted(r["item_id"] for r in sub if r["unit_price"] == mx), "unit_price": f"{mx:.2f}"}
        if "average unit price" in text:
            c1, c2 = re.search(r"average unit price, (.+) or (.+)\?", text).groups()
            a1 = mean(r["unit_price"] for r in sel(category=c1)); a2 = mean(r["unit_price"] for r in sel(category=c2))
            return c1 if a1 > a2 else c2
        if "more items" in text:
            s1, s2 = re.search(r"more items, (.+) or (.+)\?", text).groups()
            n1, n2 = len(sel(supplier=s1)), len(sel(supplier=s2))
            return "equal" if n1 == n2 else (s1 if n1 > n2 else s2)
        if "warehouse holds" in text:
            tot = {}
            for r in cat:
                tot[r["warehouse"]] = tot.get(r["warehouse"], 0) + r["quantity"]
            return max(tot, key=tot.get)
    if t == "aggregation":
        if "whole inventory" in text: return f"{sum(r['unit_price'] * r['quantity'] for r in cat):.2f}"
        if "inventory value" in text:
            c = re.search(r"of the (.+) category\?", text).group(1)
            return f"{sum(r['unit_price'] * r['quantity'] for r in sel(category=c)):.2f}"
        if "average unit price" in text:
            c = re.search(r"in the (.+) category\?", text).group(1)
            return f"{mean(r['unit_price'] for r in sel(category=c)):.2f}"
        if "units in total are stocked" in text:
            w = re.search(r"warehouse (\S+)\?", text).group(1)
            return sum(r["quantity"] for r in sel(warehouse=w))
        if "distinct categories" in text:
            s = re.search(r"does (.+) supply", text).group(1)
            return len({r["category"] for r in sel(supplier=s)})
        if "each stock status" in text: return counts(cat, "stock_status")
        if "total quantity" in text:
            c = re.search(r"quantity of (.+) items", text).group(1)
            return sum(r["quantity"] for r in sel(category=c))
    return None

mism = []
for q in qs:
    try:
        exp = recompute(q)
    except Exception as e:
        mism.append((q["question_id"], "recompute error", repr(e))); continue
    got = q["expected_answer"]
    if isinstance(got, dict) and isinstance(exp, str):
        ok = exp in (got.get("category"), got.get("supplier"), got.get("warehouse"))
    elif isinstance(got, dict) and "categories" in got and isinstance(exp, dict):
        ok = got["categories"] == exp["categories"] and got["count"] == exp["count"]
    elif isinstance(got, str) and isinstance(exp, str) and q["answer_type"] == "currency_usd":
        ok = close(float(got), float(exp), 0.006)
    else:
        ok = exp == got
    if q["answer_type"] in ("integer", "list_item_id") and q["supporting_item_ids"]:
        if q["answer_type"] == "integer" and q["question_type"] == "filtering":
            ok = ok and got == len(q["supporting_item_ids"])
        if q["answer_type"] == "list_item_id":
            ok = ok and sorted(got) == q["supporting_item_ids"]
    if not ok: mism.append((q["question_id"], got, exp))
check("rag expected answers match independent recomputation", not mism, f"mismatches={mism[:3]}")

qc = rd(RAG / "eval_questions.csv")
check("rag eval_questions.csv consistent with jsonl", len(qc) == len(qs) and all(
    json.loads(c["expected_answer_json"]) == j["expected_answer"] and c["supporting_item_ids"].split() == j["supporting_item_ids"]
    for c, j in zip(qc, qs)))

dqs = [json.loads(l) for l in open(RAG / "eval_document_questions.jsonl", encoding="utf-8")]
check("rag document question source paths are relative", all(not os.path.isabs(q["source_document"]) for q in dqs))
doc_ok = True
for q in dqs:
    p = PROJECT / q["source_document"]
    if not p.is_file() or q["expected_answer"] not in p.read_text(encoding="utf-8"):
        doc_ok = False
check("rag document answers appear verbatim in source docs", doc_ok and len(dqs) == 10, f"{len(dqs)} doc questions")

# Loader compatibility, if the loader's dependencies are installed.
sys.path.insert(0, str(PROJECT))
try:
    from rag_inventory.data import load_inventory_csv, resolve_inventory_path
except ImportError as e:
    print(f"SKIP - rag loader check (dependency unavailable: {e})")
else:
    items = load_inventory_csv(RAG_CATALOG)
    check("rag LangMind loader loads catalog", len(items) == len(cat) and all(i.is_synthetic for i in items), f"{len(items)} items")
    check("rag app resolves to LangMind catalog (no data/inventory.csv override)",
          Path(resolve_inventory_path()).resolve() == RAG_CATALOG.resolve(), str(resolve_inventory_path()))

scan_personal_data()
finish()
