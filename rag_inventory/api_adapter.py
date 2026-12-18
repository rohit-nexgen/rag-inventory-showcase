"""Optional integration hooks for the backend API layer (PyAPI's api/inventory_api).

PyAPI's discovery can point at this module explicitly, e.g.:
    RAG_QA_PROVIDER=rag_inventory.api_adapter:get_qa_pipeline
It is never imported by default and never calls a paid API (local provider only).
"""
from __future__ import annotations

from typing import Any

from .pipeline import InventoryRAGPipeline

_PIPELINE: InventoryRAGPipeline | None = None


def get_qa_pipeline() -> "QAAdapter":
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = InventoryRAGPipeline.from_csv(provider="local")
    return QAAdapter(_PIPELINE)


class QAAdapter:
    backend = "langmind"

    def __init__(self, pipeline: InventoryRAGPipeline):
        self.pipeline = pipeline

    def answer(self, question: str, top_k: int = 5, filters: dict[str, Any] | None = None) -> dict[str, Any]:
        r = self.pipeline.ask(question, k=top_k, filters=filters)
        return {
            "answer": r.answer,
            "sources": r.to_dict()["sources"],
            "backend": self.backend,
            "llm_generated": self.pipeline.provider == "openai",
            "extra": {"citations": r.citations, "synthetic_data": r.synthetic, "provider": r.provider},
        }


def get_inventory_repository() -> "RepositoryAdapter":
    return RepositoryAdapter(get_qa_pipeline().pipeline)


class RepositoryAdapter:
    def __init__(self, pipeline: InventoryRAGPipeline):
        self.pipeline = pipeline

    @staticmethod
    def _row(it) -> dict[str, Any]:
        return {
            "item_id": it.item_id, "sku": it.item_id, "name": it.name, "description": it.description,
            "category": it.category, "supplier": it.supplier, "quantity": it.quantity,
            "price": it.unit_price, "unit_price": it.unit_price, "warehouse": it.warehouse,
            "stock_status": it.stock_status, "synthetic": it.is_synthetic,
        }

    def list_items(self, query: Any) -> dict[str, Any]:
        g = lambda k, d=None: query.get(k, d) if isinstance(query, dict) else getattr(query, k, d)
        filters = {"category": g("category"), "warehouse": g("warehouse"),
                   "min_price": g("min_price"), "max_price": g("max_price")}
        if g("in_stock") is True:
            filters["in_stock"] = True
        sort_by = {"sku": "item_id", "price": "unit_price"}.get(g("sort_by", "sku"), g("sort_by", "sku"))
        docs = self.pipeline.filter_sort(filters, sort_by=sort_by, descending=g("sort_order", "asc") == "desc")
        q = (g("q") or "").lower()
        rows = [self._row(self.pipeline.by_id[d.metadata["item_id"]]) for d in docs]
        if q:
            rows = [r for r in rows if q in (r["name"] + " " + r["description"]).lower()]
        page, size = int(g("page", 1) or 1), int(g("page_size", 25) or 25)
        return {"items": rows[(page - 1) * size: page * size], "total": len(rows)}

    def get_item(self, item_id: str) -> dict[str, Any] | None:
        it = self.pipeline.by_id.get(item_id)
        return self._row(it) if it else None

    def categories(self) -> list[str]:
        return self.pipeline.categories

    def count(self) -> int:
        return len(self.pipeline.items)


_DOCSTORE = None


def get_document_store():
    """Document store sharing the QA pipeline's retriever (in memory, offline)."""
    global _DOCSTORE
    if _DOCSTORE is None:
        from .docstore import PipelineDocumentStore
        _DOCSTORE = PipelineDocumentStore(get_qa_pipeline().pipeline)
    return _DOCSTORE
