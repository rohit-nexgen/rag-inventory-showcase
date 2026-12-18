"""Integration contracts between the API layer and the RAG / data layers.

LangMind (RAG logic) and DataForge (datasets) can plug in by exposing any of
the objects described in `inventory_api.integrations` (see api/README.md).
Anything not provided falls back to the clearly labeled local fallback in
`inventory_api.fallback`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class InventoryQuery:
    q: str | None = None
    category: str | None = None
    warehouse: str | None = None
    min_price: float | None = None
    max_price: float | None = None
    in_stock: bool | None = None
    sort_by: str = "sku"
    sort_order: str = "asc"
    page: int = 1
    page_size: int = 25


@dataclass
class Page:
    items: list[dict[str, Any]]
    total: int


@dataclass
class AnswerResult:
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    # Name of the component that produced the answer, e.g. "langmind" or "local_fallback".
    backend: str = "unknown"
    # True only when a real LLM generated the text.
    llm_generated: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class InventoryRepository(Protocol):
    def list_items(self, query: InventoryQuery) -> Page: ...
    def get_item(self, item_id: str) -> dict[str, Any] | None: ...
    def categories(self) -> list[str]: ...
    def count(self) -> int: ...


@runtime_checkable
class QuestionAnswerer(Protocol):
    def answer(self, question: str, top_k: int = 5, filters: dict[str, Any] | None = None) -> Any:
        """Return an AnswerResult, a dict with at least 'answer', or a plain string."""
        ...


@runtime_checkable
class DocumentStore(Protocol):
    def ingest(self, filename: str, content: bytes, content_type: str | None = None,
               metadata: dict[str, Any] | None = None) -> Any:
        """Index a document. Return a dict / object describing it (must expose an id)."""
        ...
