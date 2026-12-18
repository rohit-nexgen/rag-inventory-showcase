"""Pydantic request/response contracts."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ErrorDetail(BaseModel):
    code: str = Field(examples=["unauthorized"])
    message: str = Field(examples=["Missing API key. Send it in the X-API-Key header."])
    details: Any | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
    request_id: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    components: dict[str, str] = Field(description="Which backend serves inventory, QA and documents")


class SortField(str, Enum):
    sku = "sku"
    name = "name"
    category = "category"
    price = "price"
    quantity = "quantity"
    warehouse = "warehouse"
    updated_at = "updated_at"


class SortOrder(str, Enum):
    asc = "asc"
    desc = "desc"


class InventoryItem(BaseModel):
    """An inventory item. Extra dataset columns are passed through."""

    model_config = ConfigDict(extra="allow")

    id: str
    sku: str | None = None
    name: str | None = None
    category: str | None = None
    brand: str | None = None
    description: str | None = None
    price: float | None = None
    quantity: int | None = None
    warehouse: str | None = None
    updated_at: str | None = None


class Pagination(BaseModel):
    page: int
    page_size: int
    total_items: int
    total_pages: int
    has_next: bool
    has_prev: bool


class InventoryListResponse(BaseModel):
    items: list[InventoryItem]
    pagination: Pagination
    filters: dict[str, Any]
    sort: dict[str, str]
    backend: str = Field(description="Data source, e.g. 'local_fallback' or the module that provided the data")


class InventoryItemResponse(BaseModel):
    item: InventoryItem
    backend: str


class CategoriesResponse(BaseModel):
    categories: list[str]
    total_items: int | None = None
    backend: str


class AskFilters(BaseModel):
    category: str | None = Field(default=None, max_length=100)
    warehouse: str | None = Field(default=None, max_length=100)


class AskRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={
        "example": {"question": "How many Lighting items are out of stock?", "top_k": 5}
    })

    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20, description="Number of sources to retrieve")
    filters: AskFilters | None = None
    include_documents: bool = Field(default=True, description="Also search uploaded documents when supported")


class Source(BaseModel):
    model_config = ConfigDict(extra="allow")

    item_id: str | None = None
    sku: str | None = None
    name: str | None = None
    score: float | None = None
    snippet: str | None = None


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    backend: str = Field(description="Component that produced the answer")
    llm_generated: bool = Field(description="False when the local fallback produced a template answer")
    document_matches: list[dict[str, Any]] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float


class DocumentRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    filename: str | None = None
    status: str | None = None
    size_bytes: int | None = None
    content_type: str | None = None
    created_at: str | None = None
    backend: str | None = None


class DocumentListResponse(BaseModel):
    documents: list[DocumentRecord]
    total: int
    backend: str


class DeleteResponse(BaseModel):
    id: str
    deleted: bool
