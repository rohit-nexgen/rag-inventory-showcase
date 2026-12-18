"""Discover and adapt LangMind (RAG) and DataForge (data) components.

Discovery order (first match wins, per component):

1. Explicit environment variables naming a module:
     RAG_INTEGRATION_MODULE   - one module that may expose several components
     RAG_INVENTORY_PROVIDER   - "package.module:attribute"
     RAG_QA_PROVIDER          - "package.module:attribute"
     RAG_DOCUMENT_PROVIDER    - "package.module:attribute"
2. Conventional module names on the project root / src (the project root is
   added to sys.path):
     inventory repository : data.inventory, dataforge.inventory, data.repository,
                            datasets.inventory, data
     question answering   : rag.pipeline, rag.qa, rag.chain, langmind.rag,
                            langmind.pipeline, rag, langmind
     documents            : rag.documents, rag.ingest, langmind.documents, rag
3. Local fallback (inventory_api.fallback), unless RAG_DISABLE_FALLBACK=1.

Recognised attribute names inside a module:
  repository : get_inventory_repository, inventory_repository, repository,
               get_repository, load_inventory, or a list/iterable of item dicts
               exposed as INVENTORY / inventory / ITEMS / items
  answerer   : get_qa_pipeline, get_answerer, qa_pipeline, pipeline, answerer,
               answer_question, ask, answer, query
  documents  : get_document_store, document_store, ingest_document, ingest

Providers may be objects, classes (instantiated with no args) or callables.
Sync and async callables are both supported. Results are normalised into the
API response models, so providers can return dicts, dataclasses, pydantic
models or LangChain-style Document objects.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import logging
import sys
from dataclasses import dataclass, is_dataclass, asdict
from pathlib import Path
from typing import Any, Callable

from .config import Settings
from .fallback import (
    FALLBACK_BACKEND,
    FallbackDocumentStore,
    FallbackInventoryRepository,
    FallbackQuestionAnswerer,
    load_inventory_file,
)
from .interfaces import AnswerResult, InventoryQuery, Page

log = logging.getLogger("inventory_api.integrations")

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPO_MODULES = ["rag_inventory.api_adapter", "data.inventory", "dataforge.inventory", "data.repository", "datasets.inventory", "data", "dataforge"]
QA_MODULES = ["rag_inventory.api_adapter", "rag.pipeline", "rag.qa", "rag.chain", "langmind.rag", "langmind.pipeline", "rag", "langmind"]
DOC_MODULES = ["rag_inventory.api_adapter", "rag.documents", "rag.ingest", "langmind.documents", "rag", "langmind"]

REPO_ATTRS = ["get_inventory_repository", "inventory_repository", "repository", "get_repository", "load_inventory"]
REPO_LIST_ATTRS = ["INVENTORY", "inventory", "ITEMS", "items", "DATA", "data"]
QA_ATTRS = ["get_qa_pipeline", "get_answerer", "qa_pipeline", "pipeline", "answerer", "answer_question", "ask",
            "answer", "query"]
DOC_ATTRS = ["get_document_store", "document_store", "ingest_document", "ingest"]


def _ensure_paths() -> None:
    for p in (PROJECT_ROOT, PROJECT_ROOT / "src"):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _import(name: str) -> Any | None:
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        # Only swallow "module itself missing"; surface broken dependencies.
        missing = exc.name or ""
        if name == missing or name.startswith(missing + "."):
            return None
        log.warning("Module %s exists but failed to import: %s", name, exc)
        return None
    except Exception as exc:  # pragma: no cover - defensive
        log.warning("Module %s failed to import: %s", name, exc)
        return None


def _resolve_spec(spec: str) -> Any | None:
    mod_name, _, attr = spec.partition(":")
    mod = _import(mod_name)
    if mod is None:
        return None
    if not attr:
        return mod
    return getattr(mod, attr, None)


def _instantiate(obj: Any) -> Any:
    """Turn a provider reference into a usable object.

    Classes are instantiated with no arguments. Zero-argument factory functions
    (e.g. LangMind's get_qa_pipeline / get_inventory_repository) are called.
    Functions that need arguments (e.g. answer_question(question)) are returned as-is.
    """
    if inspect.isclass(obj):
        try:
            return obj()
        except Exception as exc:
            log.warning("Could not instantiate %r: %s", obj, exc)
            return None
    if inspect.isfunction(obj) or inspect.ismethod(obj):
        try:
            params = inspect.signature(obj).parameters.values()
        except (TypeError, ValueError):
            return obj
        required = [p for p in params if p.default is p.empty
                    and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
        if not required:
            try:
                return obj()
            except Exception as exc:
                log.warning("Provider factory %r failed: %s", obj, exc)
                return None
    return obj


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _call_with_supported_kwargs(fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Call fn passing only the keyword arguments its signature accepts."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    params = sig.parameters
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    # Parameters already filled by positional args must not be passed again as keywords.
    positional_names = [p.name for p in params.values()
                        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)][:len(args)]
    accepted = {k: v for k, v in kwargs.items()
                if k in params and k not in positional_names
                and params[k].kind in (params[k].POSITIONAL_OR_KEYWORD, params[k].KEYWORD_ONLY)}
    # positional-only params beyond args are not used by our providers
    return fn(*args, **accepted)


def to_dict(obj: Any) -> dict[str, Any]:
    d = _to_dict(obj)
    if isinstance(d, dict) and "id" not in d:
        for alt in ("item_id", "sku", "document_id", "doc_id", "source_id"):
            if d.get(alt) is not None:
                d["id"] = str(d[alt])
                break
    return d


def _to_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if hasattr(obj, "_asdict"):
        return obj._asdict()
    if hasattr(obj, "page_content"):  # LangChain Document
        d = dict(getattr(obj, "metadata", {}) or {})
        d.setdefault("snippet", obj.page_content)
        return d
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    return {"value": obj}


# ---------------------------------------------------------------- inventory

class RepositoryAdapter:
    def __init__(self, repo: Any, backend: str) -> None:
        self.repo = repo
        self.backend = backend

    async def list_items(self, q: InventoryQuery) -> Page:
        fn = self.repo.list_items
        kwargs = dict(q=q.q, search=q.q, query=q.q, category=q.category, warehouse=q.warehouse,
                      min_price=q.min_price, max_price=q.max_price, in_stock=q.in_stock,
                      sort_by=q.sort_by, sort_order=q.sort_order, page=q.page, page_size=q.page_size,
                      limit=q.page_size, offset=(q.page - 1) * q.page_size)
        # If the provider takes our InventoryQuery directly, pass it.
        try:
            params = list(inspect.signature(fn).parameters.values())
        except (TypeError, ValueError):
            params = []
        if params and params[0].name in {"query", "q", "filters"} and len(params) == 1 and \
                params[0].kind != params[0].VAR_KEYWORD and not any(
                    p.kind == p.VAR_KEYWORD for p in params):
            result = await _maybe_await(fn(q))
        else:
            result = await _maybe_await(_call_with_supported_kwargs(fn, **kwargs))
        if isinstance(result, Page):
            page = result
        elif isinstance(result, tuple) and len(result) == 2:
            items, total = result
            page = Page([to_dict(i) for i in items], int(total))
        elif isinstance(result, dict) and "items" in result:
            items = [to_dict(i) for i in result["items"]]
            page = Page(items, int(result.get("total", len(items))))
        else:
            items = [to_dict(i) for i in result]
            page = Page(items, len(items))
        if q.in_stock is False and getattr(self.repo, "backend", None) != FALLBACK_BACKEND and \
                not isinstance(self.repo, FallbackInventoryRepository):
            # Provider ignored in_stock=false (e.g. LangMind's adapter only handles
            # in_stock=true). Re-run its query unpaginated, filter, then paginate here.
            page = await self._list_out_of_stock(fn, q, kwargs)
        return page

    async def _list_out_of_stock(self, fn: Any, q: InventoryQuery, kwargs: dict[str, Any]) -> Page:
        big = dict(kwargs, page=1, page_size=10**9, limit=10**9, offset=0, in_stock=None)
        try:
            params = list(inspect.signature(fn).parameters.values())
        except (TypeError, ValueError):
            params = []
        if params and params[0].name in {"query", "q", "filters"} and len(params) == 1 and \
                not any(p.kind == p.VAR_KEYWORD for p in params):
            from dataclasses import replace

            result = await _maybe_await(fn(replace(q, page=1, page_size=10**9, in_stock=None)))
        else:
            result = await _maybe_await(_call_with_supported_kwargs(fn, **big))
        if isinstance(result, Page):
            rows = [to_dict(i) for i in result.items]
        elif isinstance(result, tuple) and len(result) == 2:
            rows = [to_dict(i) for i in result[0]]
        elif isinstance(result, dict) and "items" in result:
            rows = [to_dict(i) for i in result["items"]]
        else:
            rows = [to_dict(i) for i in result]
        rows = [r for r in rows if int(r.get("quantity") or 0) == 0]
        start = (q.page - 1) * q.page_size
        return Page(rows[start:start + q.page_size], len(rows))

    async def get_item(self, item_id: str) -> dict[str, Any] | None:
        fn = getattr(self.repo, "get_item", None) or getattr(self.repo, "get", None)
        if fn is None:
            return None
        res = await _maybe_await(_call_with_supported_kwargs(fn, item_id, item_id=item_id, id=item_id))
        return None if res is None else to_dict(res)

    async def categories(self) -> list[str]:
        fn = getattr(self.repo, "categories", None)
        if fn is None:
            return []
        res = await _maybe_await(fn() if callable(fn) else fn)
        return sorted(str(c) for c in res)

    async def count(self) -> int | None:
        fn = getattr(self.repo, "count", None)
        if fn is None:
            return None
        res = await _maybe_await(fn() if callable(fn) else fn)
        return int(res)

    async def all_items(self) -> list[dict[str, Any]] | None:
        items = getattr(self.repo, "items", None)
        if isinstance(items, (list, tuple)):
            return [to_dict(i) for i in items]
        return None


# ---------------------------------------------------------------- QA

class AnswererAdapter:
    def __init__(self, target: Any, backend: str) -> None:
        self.target = target
        self.backend = backend

    def _fn(self) -> Callable[..., Any]:
        t = self.target
        if callable(t) and not any(hasattr(t, n) for n in ("answer", "ask", "query", "run", "invoke")):
            return t
        for name in ("answer", "ask", "query", "run", "invoke", "answer_question"):
            fn = getattr(t, name, None)
            if callable(fn):
                return fn
        if callable(t):
            return t
        raise TypeError(f"QA provider {t!r} is not callable and has no answer()/ask() method")

    async def answer(self, question: str, top_k: int, filters: dict[str, Any] | None) -> AnswerResult:
        fn = self._fn()
        raw = await _maybe_await(_call_with_supported_kwargs(
            fn, question, question=question, query=question, top_k=top_k, k=top_k, filters=filters or {}))
        return self._normalise(raw)

    @staticmethod
    def _source(s: Any) -> dict[str, Any]:
        if isinstance(s, str):
            return {"snippet": s}
        d = to_dict(s)
        meta = d.get("metadata") if isinstance(d.get("metadata"), dict) else {}
        if d.get("item_id") is None and meta.get("item_id") is not None:
            d["item_id"] = str(meta["item_id"])
        if d.get("sku") is None and d.get("item_id") is not None:
            d["sku"] = d["item_id"]
        if d.get("name") is None and meta.get("name") is not None:
            d["name"] = meta["name"]
        if d.get("snippet") is None and d.get("text") is not None:
            d["snippet"] = d["text"]
        return d

    def _normalise(self, raw: Any) -> AnswerResult:
        if isinstance(raw, AnswerResult):
            if raw.backend in ("unknown", ""):
                raw.backend = self.backend
            return raw
        if isinstance(raw, str):
            return AnswerResult(answer=raw, backend=self.backend, llm_generated=self.backend != FALLBACK_BACKEND)
        if isinstance(raw, tuple) and len(raw) == 2:
            raw = {"answer": raw[0], "sources": raw[1]}
        d = to_dict(raw)
        answer = d.get("answer") or d.get("result") or d.get("response") or d.get("output_text") or d.get("text") or ""
        srcs = d.get("sources") or d.get("source_documents") or d.get("contexts") or d.get("context") or []
        sources = [self._source(s) for s in srcs]
        nested = d.get("extra")
        if isinstance(nested, dict):
            d = {**{k: v for k, v in d.items() if k != "extra"}, **nested}
        known = {"answer", "result", "response", "output_text", "text", "sources", "source_documents",
                 "contexts", "context", "backend", "llm_generated"}
        return AnswerResult(
            answer=str(answer),
            sources=sources,
            backend=str(d.get("backend") or self.backend),
            llm_generated=bool(d.get("llm_generated", self.backend != FALLBACK_BACKEND)),
            extra={k: v for k, v in d.items() if k not in known},
        )


# ---------------------------------------------------------------- documents

class DocumentStoreAdapter:
    def __init__(self, target: Any, backend: str) -> None:
        self.target = target
        self.backend = backend

    def _method(self, *names: str) -> Callable[..., Any] | None:
        for n in names:
            fn = getattr(self.target, n, None)
            if callable(fn):
                return fn
        return None

    async def ingest(self, filename: str, content: bytes, content_type: str | None,
                     metadata: dict[str, Any] | None) -> dict[str, Any]:
        fn = self._method("ingest", "ingest_document", "add_document", "add")
        if fn is None and callable(self.target):
            fn = self.target
        if fn is None:
            raise NotImplementedError("document provider has no ingest method")
        res = await _maybe_await(_call_with_supported_kwargs(
            fn, filename, content, filename=filename, content=content, data=content,
            content_type=content_type, metadata=metadata or {}))
        if isinstance(res, str):
            return {"id": res, "filename": filename, "status": "indexed"}
        d = to_dict(res)
        if "id" not in d:
            for alt in ("document_id", "doc_id"):
                if alt in d:
                    d["id"] = d[alt]
                    break
        d.setdefault("filename", filename)
        d.setdefault("status", "indexed")
        return d

    async def list(self) -> list[dict[str, Any]] | None:
        fn = self._method("list", "list_documents")
        if fn is None:
            return None
        return [to_dict(d) for d in await _maybe_await(fn())]

    async def get(self, doc_id: str) -> dict[str, Any] | None:
        fn = self._method("get", "get_document")
        if fn is None:
            return None
        res = await _maybe_await(_call_with_supported_kwargs(fn, doc_id, document_id=doc_id, doc_id=doc_id))
        return None if res is None else to_dict(res)

    async def delete(self, doc_id: str) -> bool | None:
        fn = self._method("delete", "delete_document", "remove")
        if fn is None:
            return None
        res = await _maybe_await(_call_with_supported_kwargs(fn, doc_id, document_id=doc_id, doc_id=doc_id))
        return True if res is None else bool(res)


# ---------------------------------------------------------------- discovery

@dataclass
class Components:
    repository: RepositoryAdapter
    answerer: AnswererAdapter
    documents: DocumentStoreAdapter
    fallback_documents: FallbackDocumentStore | None
    notes: list[str]


def _find(modules: list[str], attrs: list[str], explicit: str | None, shared: Any | None) -> tuple[Any, str] | None:
    if explicit:
        obj = _resolve_spec(explicit)
        if obj is not None:
            return _instantiate(obj), explicit
        log.warning("Configured provider %s not found", explicit)
    candidates: list[tuple[Any, str]] = []
    if shared is not None:
        candidates.append((shared, "RAG_INTEGRATION_MODULE"))
    for m in modules:
        mod = _import(m)
        if mod is not None:
            candidates.append((mod, m))
    for obj, label in candidates:
        for a in attrs:
            found = getattr(obj, a, None)
            if found is not None:
                inst = _instantiate(found)
                if inst is not None:
                    return inst, f"{label}.{a}" if label != "RAG_INTEGRATION_MODULE" else f"{a}"
    return None


def _find_repo_list(shared: Any | None) -> tuple[list[dict[str, Any]], str] | None:
    mods: list[tuple[Any, str]] = []
    if shared is not None:
        mods.append((shared, "RAG_INTEGRATION_MODULE"))
    for m in REPO_MODULES:
        mod = _import(m)
        if mod is not None:
            mods.append((mod, m))
    for mod, label in mods:
        for a in REPO_LIST_ATTRS:
            val = getattr(mod, a, None)
            if isinstance(val, (list, tuple)) and val and isinstance(val[0], dict):
                return [dict(v) for v in val], f"{label}.{a}"
    return None


def build_components(settings: Settings) -> Components:
    import os

    _ensure_paths()
    notes: list[str] = []
    shared = None
    shared_name = os.environ.get("RAG_INTEGRATION_MODULE")
    if shared_name:
        shared = _import(shared_name)
        if shared is None:
            notes.append(f"RAG_INTEGRATION_MODULE={shared_name} could not be imported")

    # inventory
    repo_adapter: RepositoryAdapter | None = None
    found = _find(REPO_MODULES, REPO_ATTRS, os.environ.get("RAG_INVENTORY_PROVIDER"), shared)
    if found is not None:
        obj, label = found
        if isinstance(obj, (list, tuple)):
            repo_adapter = RepositoryAdapter(
                FallbackInventoryRepository([dict(to_dict(i)) for i in obj], source=label), label)
        elif hasattr(obj, "list_items"):
            repo_adapter = RepositoryAdapter(obj, label)
    if repo_adapter is None:
        lst = _find_repo_list(shared)
        if lst is not None:
            items, label = lst
            repo_adapter = RepositoryAdapter(FallbackInventoryRepository(items, source=label), label)
    if repo_adapter is None and settings.inventory_data_path:
        items = load_inventory_file(settings.inventory_data_path)
        repo_adapter = RepositoryAdapter(
            FallbackInventoryRepository(items, source=f"file:{settings.inventory_data_path}"), "file")
    if repo_adapter is None:
        if not settings.enable_fallback:
            raise RuntimeError("No inventory provider found and fallback disabled")
        repo_adapter = RepositoryAdapter(FallbackInventoryRepository(), FALLBACK_BACKEND)
        notes.append("inventory: local fallback (generated synthetic sample)")
    else:
        notes.append(f"inventory: {repo_adapter.backend}")

    # documents
    fallback_docs: FallbackDocumentStore | None = None
    found = _find(DOC_MODULES, DOC_ATTRS, os.environ.get("RAG_DOCUMENT_PROVIDER"), shared)
    if found is not None and (hasattr(found[0], "ingest") or hasattr(found[0], "ingest_document")):
        docs = DocumentStoreAdapter(found[0], found[1])
        notes.append(f"documents: {found[1]}")
    else:
        fallback_docs = FallbackDocumentStore()
        docs = DocumentStoreAdapter(fallback_docs, FALLBACK_BACKEND)
        notes.append("documents: local fallback (in-memory)")

    # QA
    found = _find(QA_MODULES, QA_ATTRS, os.environ.get("RAG_QA_PROVIDER"), shared)
    if found is not None:
        answerer = AnswererAdapter(found[0], found[1])
        notes.append(f"qa: {found[1]}")
    else:
        if not settings.enable_fallback:
            raise RuntimeError("No QA provider found and fallback disabled")
        repo_obj = repo_adapter.repo
        if not isinstance(repo_obj, FallbackInventoryRepository):
            # Wrap external data in the fallback repository interface if it exposes items.
            items = getattr(repo_obj, "items", None)
            repo_obj = FallbackInventoryRepository(
                [to_dict(i) for i in items] if isinstance(items, (list, tuple)) else [],
                source=repo_adapter.backend)
        answerer = AnswererAdapter(FallbackQuestionAnswerer(repo_obj, fallback_docs), FALLBACK_BACKEND)
        notes.append("qa: local fallback (lexical retrieval, template answers, not LLM output)")

    # If no document provider exists but LangMind's adapter is present, use its pipeline so
    # uploaded documents are chunked and indexed into the same retriever used for /ask.
    if fallback_docs is not None:
        lm = _import("rag_inventory.api_adapter")
        if lm is not None and hasattr(lm, "get_qa_pipeline"):
            try:
                from .langmind_documents import LangMindDocumentStore

                store = LangMindDocumentStore(lm.get_qa_pipeline().pipeline)
                fallback_docs = None
                docs = DocumentStoreAdapter(store, "rag_inventory (LangMind pipeline index)")
                notes[-2] = f"documents: {docs.backend}"
            except Exception as exc:  # pragma: no cover - defensive
                log.warning("Could not attach LangMind document store: %s", exc)

    return Components(repo_adapter, answerer, docs, fallback_docs, notes)
