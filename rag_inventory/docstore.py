"""In-memory document store for document intelligence (offline).

Uploaded/added text documents are chunked and indexed into the same hybrid retriever the
QA pipeline uses, so questions can be answered and cited from them. Nothing is written to disk.
"""
from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any

from .documents import build_corpus, text_document_to_chunks

SUPPORTED_SUFFIXES = {".txt", ".md", ".csv", ".json", ".tsv", ".log"}


class PipelineDocumentStore:
    backend = "langmind"

    def __init__(self, pipeline: Any):
        self.pipeline = pipeline
        self._docs: dict[str, dict[str, Any]] = {}
        self._chunks: dict[str, list] = {}
        self._lock = threading.Lock()

    def ingest(self, filename: str, content: bytes | str, content_type: str | None = None,
               metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise ValueError(f"unsupported document type {suffix or '(none)'}; supported: {sorted(SUPPORTED_SUFFIXES)}")
        if isinstance(content, str):
            content = content.encode("utf-8")
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            text = content.decode("latin-1")
        if not text.strip():
            raise ValueError("document is empty")
        doc_id = "doc-" + uuid.uuid4().hex[:12]
        chunks = text_document_to_chunks(Path(filename).name, text)
        for c in chunks:
            c.metadata["document_id"] = doc_id
        rec = {"id": doc_id, "filename": Path(filename).name, "chunks": len(chunks),
               "size_bytes": len(content), "status": "indexed", "backend": self.backend,
               "metadata": dict(metadata or {})}
        with self._lock:
            self._docs[doc_id] = rec
            self._chunks[doc_id] = chunks
            self._reindex_locked()
        return dict(rec)

    def _reindex_locked(self) -> None:
        corpus = build_corpus(self.pipeline.items, self.pipeline.documents)
        for chunks in self._chunks.values():
            corpus.extend(chunks)
        self.pipeline.retriever.index(corpus)

    def list(self) -> list[dict[str, Any]]:
        preloaded = [{"id": f"DOC:{name}", "filename": name, "status": "indexed", "preloaded": True}
                     for name, _ in (self.pipeline.documents or [])]
        with self._lock:
            return preloaded + [dict(d) for d in self._docs.values()]

    def get(self, doc_id: str) -> dict[str, Any] | None:
        for d in self.list():
            if d["id"] == doc_id:
                return d
        return None

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self._docs:
                return False
            del self._docs[doc_id]
            del self._chunks[doc_id]
            self._reindex_locked()
            return True
