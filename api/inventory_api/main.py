"""FastAPI application: routes, auth, rate limiting, error handling."""

from __future__ import annotations

import json
import logging
import math
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, File, Form, Query, Request, UploadFile

from . import __version__
from .auth import hash_key, key_is_valid, require_api_key
from .config import Settings
from .errors import ApiError, error_body, register_error_handlers
from .fallback import FallbackDocumentStore, UnsupportedDocumentType
from .integrations import Components, build_components, to_dict
from .interfaces import InventoryQuery
from .rate_limit import SlidingWindowRateLimiter
from .schemas import (
    AskRequest,
    AskResponse,
    CategoriesResponse,
    DeleteResponse,
    DocumentListResponse,
    DocumentRecord,
    ErrorResponse,
    HealthResponse,
    InventoryItemResponse,
    InventoryListResponse,
    SortField,
    SortOrder,
)

log = logging.getLogger("inventory_api")

COMMON_ERRORS: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse, "description": "Missing or invalid X-API-Key"},
    422: {"model": ErrorResponse, "description": "Validation error"},
    429: {"model": ErrorResponse, "description": "Rate limit exceeded (see Retry-After header)"},
}
NOT_FOUND = {404: {"model": ErrorResponse, "description": "Not found"}}


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def create_app(settings: Settings | None = None, components: Components | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    components = components or build_components(settings)

    app = FastAPI(
        title="RAG Inventory Showcase API",
        version=__version__,
        description=(
            "Backend API for a RAG-powered inventory question-answering and document "
            "intelligence demo. Authenticate with the X-API-Key header."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
    )
    app.state.settings = settings
    app.state.components = components
    app.state.limiter = SlidingWindowRateLimiter(settings.rate_limit_window_seconds)
    register_error_handlers(app)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        from fastapi.responses import JSONResponse

        request.state.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        response = None
        rl_headers: dict[str, str] = {}

        provided = request.headers.get("X-API-Key")
        if provided and key_is_valid(provided, settings.api_keys):
            ident, limit = "key:" + hash_key(provided), settings.rate_limit_requests
        else:
            ident, limit = "ip:" + _client_ip(request), settings.rate_limit_anon_requests
        res = app.state.limiter.check(ident, limit)
        rl_headers = {
            "X-RateLimit-Limit": str(res.limit),
            "X-RateLimit-Remaining": str(res.remaining),
            "X-RateLimit-Reset": str(res.reset),
        }
        if not res.allowed:
            response = JSONResponse(
                status_code=429,
                content=error_body(request, "rate_limited",
                                   f"Rate limit exceeded. Retry in {res.retry_after} seconds.",
                                   {"limit": res.limit,
                                    "window_seconds": settings.rate_limit_window_seconds}),
                headers={**rl_headers, "Retry-After": str(res.retry_after)},
            )

        if response is None:
            try:
                response = await call_next(request)
            except Exception:  # ensure a JSON envelope even for unexpected errors
                log.exception("Unhandled error")
                response = JSONResponse(status_code=500,
                                        content=error_body(request, "internal_error", "Internal server error"))
        for k, v in rl_headers.items():
            response.headers.setdefault(k, v)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    # ------------------------------------------------------------ health
    @app.get("/health", response_model=HealthResponse, tags=["health"],
             responses={429: COMMON_ERRORS[429]},
             summary="Health check (no auth, rate limited per IP)")
    async def health() -> HealthResponse:
        c = app.state.components
        return HealthResponse(version=__version__, components={
            "inventory": c.repository.backend,
            "qa": c.answerer.backend,
            "documents": c.documents.backend,
        })

    # ------------------------------------------------------------ inventory
    inv_router = APIRouter(prefix="/api/v1/inventory", tags=["inventory"],
                           dependencies=[Depends(require_api_key)])

    @inv_router.get("", response_model=InventoryListResponse, responses=COMMON_ERRORS,
             summary="List, search, filter and sort inventory items (paginated)")
    async def list_inventory(
        q: str | None = Query(None, max_length=200, description="Keyword search across item fields"),
        category: str | None = Query(None, max_length=100),
        warehouse: str | None = Query(None, max_length=100),
        min_price: float | None = Query(None, ge=0),
        max_price: float | None = Query(None, ge=0),
        in_stock: bool | None = Query(None),
        sort_by: SortField = Query(SortField.sku),
        sort_order: SortOrder = Query(SortOrder.asc),
        page: int = Query(1, ge=1),
        page_size: int = Query(25, ge=1, le=100),
    ) -> InventoryListResponse:
        if min_price is not None and max_price is not None and min_price > max_price:
            raise ApiError(422, "validation_error", "min_price cannot be greater than max_price")
        query = InventoryQuery(q=q, category=category, warehouse=warehouse, min_price=min_price,
                               max_price=max_price, in_stock=in_stock, sort_by=sort_by.value,
                               sort_order=sort_order.value, page=page, page_size=page_size)
        repo = app.state.components.repository
        result = await repo.list_items(query)
        total_pages = math.ceil(result.total / page_size) if result.total else 0
        return InventoryListResponse(
            items=[to_dict(i) for i in result.items],
            pagination=dict(page=page, page_size=page_size, total_items=result.total,
                            total_pages=total_pages, has_next=page < total_pages, has_prev=page > 1),
            filters={k: v for k, v in dict(q=q, category=category, warehouse=warehouse, min_price=min_price,
                                           max_price=max_price, in_stock=in_stock).items() if v is not None},
            sort={"sort_by": sort_by.value, "sort_order": sort_order.value},
            backend=repo.backend,
        )

    @inv_router.get("/categories", response_model=CategoriesResponse, responses=COMMON_ERRORS,
             summary="List inventory categories")
    async def categories() -> CategoriesResponse:
        repo = app.state.components.repository
        return CategoriesResponse(categories=await repo.categories(), total_items=await repo.count(),
                                  backend=repo.backend)

    @inv_router.get("/{item_id}", response_model=InventoryItemResponse,
             responses={**COMMON_ERRORS, **NOT_FOUND},
             summary="Look up one inventory item by id or SKU")
    async def get_item(item_id: str) -> InventoryItemResponse:
        repo = app.state.components.repository
        item = await repo.get_item(item_id)
        if item is None:
            raise ApiError(404, "not_found", f"Inventory item '{item_id}' not found")
        return InventoryItemResponse(item=item, backend=repo.backend)

    # ------------------------------------------------------------ ask (RAG)
    @app.post("/api/v1/ask", response_model=AskResponse, tags=["qa"], dependencies=[Depends(require_api_key)],
              responses={**COMMON_ERRORS, 503: {"model": ErrorResponse, "description": "QA backend failed"}},
              summary="Ask a question about the inventory (RAG question answering)")
    async def ask(body: AskRequest) -> AskResponse:
        start = time.perf_counter()
        answerer = app.state.components.answerer
        filters = body.filters.model_dump(exclude_none=True) if body.filters else {}
        try:
            result = await answerer.answer(body.question, body.top_k, filters)
        except Exception as exc:
            log.exception("QA backend error")
            raise ApiError(503, "service_unavailable", "Question answering backend failed") from exc
        extra = dict(result.extra)
        doc_matches = extra.pop("document_matches", []) if body.include_documents else []
        extra.pop("document_matches", None)
        return AskResponse(
            question=body.question,
            answer=result.answer,
            sources=[to_dict(s) for s in result.sources],
            backend=result.backend,
            llm_generated=result.llm_generated,
            document_matches=doc_matches or [],
            extra=extra,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    # ------------------------------------------------------------ documents
    docs_router = APIRouter(prefix="/api/v1/documents", tags=["documents"],
                            dependencies=[Depends(require_api_key)])

    @docs_router.post("", response_model=DocumentRecord, status_code=201,
              responses={**COMMON_ERRORS,
                         413: {"model": ErrorResponse, "description": "File too large"},
                         415: {"model": ErrorResponse, "description": "Unsupported document type"}},
              summary="Upload and ingest a document (multipart/form-data)")
    async def upload_document(
        file: UploadFile = File(..., description="Text document (.txt, .md, .csv, .json, .tsv, .log)"),
        metadata: str | None = Form(None, description="Optional JSON object with metadata"),
    ) -> DocumentRecord:
        meta: dict[str, Any] = {}
        if metadata:
            try:
                meta = json.loads(metadata)
                if not isinstance(meta, dict):
                    raise ValueError
            except ValueError:
                raise ApiError(422, "validation_error", "metadata must be a JSON object")
        filename = Path(file.filename or "").name
        if not filename:
            raise ApiError(422, "validation_error", "Uploaded file must have a filename")
        suffix = Path(filename).suffix.lower()
        content = await file.read(settings.max_upload_bytes + 1)
        if len(content) > settings.max_upload_bytes:
            raise ApiError(413, "payload_too_large",
                           f"File exceeds the {settings.max_upload_bytes} byte limit")
        if not content:
            raise ApiError(422, "validation_error", "Uploaded file is empty")
        if suffix not in FallbackDocumentStore.SUPPORTED_SUFFIXES:
            raise ApiError(415, "unsupported_media_type",
                           f"Unsupported document type '{suffix or '(none)'}'",
                           {"supported": sorted(FallbackDocumentStore.SUPPORTED_SUFFIXES)})
        try:
            rec = await app.state.components.documents.ingest(filename, content, file.content_type, meta)
        except UnsupportedDocumentType as exc:
            raise ApiError(415, "unsupported_media_type",
                           f"Unsupported document type '{exc.suffix}'",
                           {"supported": sorted(FallbackDocumentStore.SUPPORTED_SUFFIXES)}) from exc
        except Exception as exc:
            log.exception("Document ingestion failed")
            raise ApiError(503, "service_unavailable", "Document ingestion failed") from exc
        rec = to_dict(rec)
        rec.setdefault("size_bytes", len(content))
        rec.setdefault("content_type", file.content_type)
        rec.setdefault("backend", app.state.components.documents.backend)
        rec["id"] = str(rec.get("id") or uuid.uuid4().hex)
        return DocumentRecord(**rec)

    @docs_router.get("", response_model=DocumentListResponse, responses=COMMON_ERRORS,
             summary="List ingested documents")
    async def list_documents() -> DocumentListResponse:
        store = app.state.components.documents
        items = await store.list()
        if items is None:
            raise ApiError(501, "not_implemented", "The document backend does not support listing")
        return DocumentListResponse(documents=[{**to_dict(d), "id": str(to_dict(d).get("id"))} for d in items],
                                    total=len(items), backend=store.backend)

    @docs_router.get("/{document_id}", response_model=DocumentRecord,
             responses={**COMMON_ERRORS, **NOT_FOUND},
             summary="Get one ingested document's metadata")
    async def get_document(document_id: str) -> DocumentRecord:
        store = app.state.components.documents
        d = await store.get(document_id)
        if d is None:
            raise ApiError(404, "not_found", f"Document '{document_id}' not found")
        return DocumentRecord(**{**d, "id": str(d.get("id", document_id))})

    @docs_router.delete("/{document_id}", response_model=DeleteResponse,
                responses={**COMMON_ERRORS, **NOT_FOUND},
                summary="Delete an ingested document")
    async def delete_document(document_id: str) -> DeleteResponse:
        store = app.state.components.documents
        ok = await store.delete(document_id)
        if ok is None:
            raise ApiError(501, "not_implemented", "The document backend does not support deletion")
        if not ok:
            raise ApiError(404, "not_found", f"Document '{document_id}' not found")
        return DeleteResponse(id=document_id, deleted=True)

    app.include_router(inv_router)
    app.include_router(docs_router)

    return app


app = create_app()
