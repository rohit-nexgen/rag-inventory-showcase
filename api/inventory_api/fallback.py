"""LOCAL FALLBACK - used only when LangMind / DataForge code is not plugged in.

* Inventory: a deterministic, synthetic sample inventory (5,200 items) generated
  in memory, or loaded from a JSON/CSV file given by RAG_INVENTORY_DATA.
* Retrieval: plain lexical (keyword overlap) scoring. No embeddings.
* Answers: extractive templates built from the retrieved rows. NOT LLM output.
"""

from __future__ import annotations

import csv
import io
import json
import random
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .interfaces import AnswerResult, InventoryQuery, Page

FALLBACK_BACKEND = "local_fallback"

_CATEGORIES = {
    "Power Tools": ["Drill", "Impact Driver", "Circular Saw", "Angle Grinder", "Orbital Sander"],
    "Hand Tools": ["Claw Hammer", "Adjustable Wrench", "Screwdriver Set", "Pliers", "Utility Knife"],
    "Lighting": ["LED Bulb", "Work Light", "Flood Light", "Strip Light", "Desk Lamp"],
    "Safety": ["Safety Glasses", "Work Gloves", "Hard Hat", "Ear Protection", "Respirator"],
    "Electrical": ["Extension Cord", "Circuit Breaker", "Outlet", "Wire Spool", "Junction Box"],
    "Plumbing": ["Ball Valve", "PVC Pipe", "Faucet", "Pipe Fitting", "Drain Snake"],
    "Storage": ["Tool Box", "Shelving Unit", "Storage Bin", "Parts Organizer", "Cabinet"],
    "Fasteners": ["Wood Screw Pack", "Anchor Bolt", "Hex Nut Pack", "Washer Pack", "Nail Box"],
}
_BRANDS = ["Northline", "Voltmark", "Ironpeak", "Brightwell", "Cedar & Co", "Maxform"]
_WAREHOUSES = ["Miami-A", "Miami-B", "Orlando-A", "Tampa-A"]
_SIZES = ["Compact", "Standard", "Heavy-Duty", "Pro", "Mini"]

SORT_FIELDS = {"sku", "name", "category", "price", "quantity", "warehouse", "updated_at"}


def generate_sample_inventory(n: int = 5200, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cats = list(_CATEGORIES)
    items = []
    for i in range(1, n + 1):
        cat = cats[i % len(cats)]
        base = rng.choice(_CATEGORIES[cat])
        brand = rng.choice(_BRANDS)
        size = rng.choice(_SIZES)
        name = f"{brand} {size} {base}"
        qty = rng.choice([0, 0, 3, 8, 15, 25, 40, 60, 120, 250])
        items.append({
            "id": f"ITM-{i:05d}",
            "sku": f"{cat[:3].upper()}-{i:05d}",
            "name": name,
            "category": cat,
            "brand": brand,
            "description": f"{size} {base.lower()} by {brand} for professional and DIY use.",
            "price": round(rng.uniform(2.5, 450.0), 2),
            "quantity": qty,
            "warehouse": rng.choice(_WAREHOUSES),
            "updated_at": f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}T00:00:00Z",
        })
    return items


def _coerce(row: dict[str, Any], idx: int) -> dict[str, Any]:
    out = dict(row)
    out.setdefault("id", out.get("sku") or f"ITM-{idx:05d}")
    out["id"] = str(out["id"])
    if "price" in out and out["price"] not in (None, ""):
        try:
            out["price"] = float(out["price"])
        except (TypeError, ValueError):
            pass
    if "quantity" in out and out["quantity"] not in (None, ""):
        try:
            out["quantity"] = int(float(out["quantity"]))
        except (TypeError, ValueError):
            pass
    return out


def load_inventory_file(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".csv":
        rows = list(csv.DictReader(io.StringIO(text)))
    else:
        data = json.loads(text)
        rows = data["items"] if isinstance(data, dict) and "items" in data else data
    return [_coerce(r, i) for i, r in enumerate(rows, 1)]


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1]


def _item_text(item: dict[str, Any]) -> str:
    return " ".join(str(v) for k, v in item.items() if k not in {"updated_at"} and v is not None)


class FallbackInventoryRepository:
    backend = FALLBACK_BACKEND

    def __init__(self, items: list[dict[str, Any]] | None = None, source: str = "generated_sample") -> None:
        self._items = items if items is not None else generate_sample_inventory()
        self.source = source
        self._by_id = {str(it["id"]): it for it in self._items}
        self._by_sku = {str(it.get("sku")): it for it in self._items if it.get("sku")}

    @property
    def items(self) -> list[dict[str, Any]]:
        return self._items

    def count(self) -> int:
        return len(self._items)

    def categories(self) -> list[str]:
        return sorted({str(it.get("category")) for it in self._items if it.get("category")})

    def get_item(self, item_id: str) -> dict[str, Any] | None:
        return self._by_id.get(item_id) or self._by_sku.get(item_id)

    def list_items(self, qy: InventoryQuery) -> Page:
        rows = self._items
        if qy.q:
            terms = _tokens(qy.q) or [qy.q.lower()]
            rows = [r for r in rows if all(t in _item_text(r).lower() for t in terms)]
        if qy.category:
            rows = [r for r in rows if str(r.get("category", "")).lower() == qy.category.lower()]
        if qy.warehouse:
            rows = [r for r in rows if str(r.get("warehouse", "")).lower() == qy.warehouse.lower()]
        if qy.min_price is not None:
            rows = [r for r in rows if isinstance(r.get("price"), (int, float)) and r["price"] >= qy.min_price]
        if qy.max_price is not None:
            rows = [r for r in rows if isinstance(r.get("price"), (int, float)) and r["price"] <= qy.max_price]
        if qy.in_stock is not None:
            rows = [r for r in rows if (int(r.get("quantity") or 0) > 0) == qy.in_stock]

        field = qy.sort_by if qy.sort_by in SORT_FIELDS else "sku"
        numeric = field in {"price", "quantity"}

        def key(r: dict[str, Any]):
            v = r.get(field)
            if numeric:
                return (v is None, float(v) if isinstance(v, (int, float)) else 0.0)
            return (v is None, str(v or "").lower())

        rows = sorted(rows, key=key, reverse=qy.sort_order == "desc")
        total = len(rows)
        start = (qy.page - 1) * qy.page_size
        return Page(items=rows[start:start + qy.page_size], total=total)


class UnsupportedDocumentType(ValueError):
    def __init__(self, suffix: str) -> None:
        super().__init__(suffix)
        self.suffix = suffix


class FallbackDocumentStore:
    """Keeps uploaded text documents in memory and supports keyword search over them."""

    backend = FALLBACK_BACKEND
    SUPPORTED_SUFFIXES = {".txt", ".md", ".csv", ".json", ".tsv", ".log"}

    def __init__(self) -> None:
        self._docs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def ingest(self, filename: str, content: bytes, content_type: str | None = None,
               metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        suffix = Path(filename).suffix.lower()
        if suffix not in self.SUPPORTED_SUFFIXES:
            raise UnsupportedDocumentType(suffix or "(none)")
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            text = content.decode("latin-1")
        doc_id = "doc-" + uuid.uuid4().hex[:12]
        rec = {
            "id": doc_id,
            "filename": filename,
            "content_type": content_type,
            "size_bytes": len(content),
            "characters": len(text),
            "chunks": max(1, (len(text) + 999) // 1000) if text else 0,
            "status": "indexed",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
            "backend": self.backend,
        }
        with self._lock:
            self._docs[doc_id] = {**rec, "_text": text}
        return rec

    def _public(self, d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "_text"}

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._public(d) for d in self._docs.values()]

    def get(self, doc_id: str) -> dict[str, Any] | None:
        with self._lock:
            d = self._docs.get(doc_id)
            return None if d is None else self._public(d)

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            return self._docs.pop(doc_id, None) is not None

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        terms = set(_tokens(query))
        scored = []
        with self._lock:
            docs = list(self._docs.values())
        for d in docs:
            words = _tokens(d["_text"])
            if not words:
                continue
            hits = sum(1 for w in words if w in terms)
            if hits:
                scored.append((hits, {"document_id": d["id"], "filename": d["filename"],
                                      "score": round(hits / len(words), 4),
                                      "snippet": d["_text"][:300].strip()}))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [s for _, s in scored[:top_k]]


class FallbackQuestionAnswerer:
    """Lexical retrieval + extractive template answer. Not an LLM."""

    backend = FALLBACK_BACKEND

    def __init__(self, repo: FallbackInventoryRepository, docs: FallbackDocumentStore | None = None) -> None:
        self.repo = repo
        self.docs = docs

    def _score(self, question_terms: set[str], item: dict[str, Any]) -> float:
        words = set(_tokens(_item_text(item)))
        if not words:
            return 0.0
        matched = sum(1 for w in words if w in question_terms)
        return matched / (len(question_terms) or 1)

    def answer(self, question: str, top_k: int = 5, filters: dict[str, Any] | None = None) -> AnswerResult:
        filters = filters or {}
        terms = set(_tokens(question))
        ql = question.lower()
        rows = self.repo.items
        if filters.get("category"):
            rows = [r for r in rows if str(r.get("category", "")).lower() == str(filters["category"]).lower()]
        if filters.get("warehouse"):
            rows = [r for r in rows if str(r.get("warehouse", "")).lower() == str(filters["warehouse"]).lower()]

        aggregate = None
        if any(p in ql for p in ("out of stock", "out-of-stock", "zero stock")):
            subset = [r for r in rows if int(r.get("quantity") or 0) == 0]
            aggregate = f"{len(subset)} of {len(rows)} items are out of stock"
            rows = subset
        elif any(p in ql for p in ("how many", "count", "total number")):
            cat_match = [c for c in self.repo.categories() if c.lower() in ql]
            subset = [r for r in rows if not cat_match or r.get("category") in cat_match]
            label = f" in {', '.join(cat_match)}" if cat_match else ""
            aggregate = f"There are {len(subset)} items{label} (out of {len(self.repo.items)} total)"
            rows = subset
        elif "low stock" in ql or "running low" in ql:
            subset = [r for r in rows if 0 < int(r.get("quantity") or 0) <= 10]
            aggregate = f"{len(subset)} items have low stock (1-10 units)"
            rows = subset

        scored = sorted(((self._score(terms, r), r) for r in rows), key=lambda x: x[0], reverse=True)
        if "cheapest" in ql or "lowest price" in ql:
            pool = [r for s, r in scored if s > 0] or list(rows)
            picked = [(1.0, r) for r in sorted(pool, key=lambda r: float(r.get("price") or 0))[:top_k]]
        elif "most expensive" in ql or "highest price" in ql:
            pool = [r for s, r in scored if s > 0] or list(rows)
            picked = [(1.0, r) for r in sorted(pool, key=lambda r: float(r.get("price") or 0), reverse=True)[:top_k]]
        else:
            picked = [(s, r) for s, r in scored[:top_k] if s > 0] or scored[:top_k]

        sources = [{
            "item_id": r.get("id"), "sku": r.get("sku"), "name": r.get("name"),
            "category": r.get("category"), "price": r.get("price"), "quantity": r.get("quantity"),
            "warehouse": r.get("warehouse"), "score": round(s, 4),
        } for s, r in picked]

        lines = [f"- {s['name']} (SKU {s['sku']}): " + "$" + f"{s['price']}, qty {s['quantity']}, {s['warehouse']}"
                 for s in sources]
        if aggregate:
            answer = aggregate + "."
        elif sources:
            answer = "Top matching inventory items:"
        else:
            answer = "No matching inventory items were found."
        if lines:
            answer += "\n" + "\n".join(lines)
        answer = "[Local fallback: keyword retrieval with a template answer, not LLM output] " + answer

        doc_hits = self.docs.search(question) if self.docs is not None else []
        return AnswerResult(answer=answer, sources=sources, backend=self.backend, llm_generated=False,
                            extra={"document_matches": doc_hits, "retrieval": "lexical"})
