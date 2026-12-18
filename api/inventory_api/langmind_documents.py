"""Document store backed by LangMind's rag_inventory pipeline.

Uploaded text documents are chunked with LangMind's text_document_to_chunks
and added to the same hybrid retriever the QA pipeline uses, so /api/v1/ask can
cite them. State is in memory (demo-grade) and resets on restart.
"""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .fallback import UnsupportedDocumentType


class LangMindDocumentStore:
    backend = "rag_inventory"
    SUPPORTED_SUFFIXES = {".txt", ".md", ".csv", ".json", ".tsv", ".log"}

    def __init__(self, pipeline: Any) -> None:
        self.pipeline = pipeline
        self._docs: dict[str, dict[str, Any]] = {}
        self._chunks: dict[str, list[Any]] = {}
        self._lock = threading.Lock()
        # Documents LangMind loaded from disk at startup.
        self._preloaded = [
            {"id": f"DOC:{name}", "filename": name, "status": "indexed", "backend": self.backend,
             "preloaded": True, "size_bytes": len(text.encode("utf-8"))}
            for name, text in (getattr(pipeline, "documents", None) or [])
        ]

    def ingest(self, filename: str, content: bytes, content_type: str | None = None,
               metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        from rag_inventory.documents import text_document_to_chunks

        suffix = Path(filename).suffix.lower()
        if suffix not in self.SUPPORTED_SUFFIXES:
            raise UnsupportedDocumentType(suffix or "(none)")
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            text = content.decode("latin-1")
        doc_id = "doc-" + uuid.uuid4().hex[:12]
        chunks = text_document_to_chunks(filename, text)
        for c in chunks:
            c.metadata["document_id"] = doc_id
            if metadata:
                c.metadata["upload_metadata"] = dict(metadata)
        rec = {
            "id": doc_id,
            "filename": filename,
            "content_type": content_type,
            "size_bytes": len(content),
            "characters": len(text),
            "chunks": len(chunks),
            "status": "indexed",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
            "backend": self.backend,
        }
        with self._lock:
            self._docs[doc_id] = rec
            self._chunks[doc_id] = chunks
            self._reindex_locked()
        return rec

    def _reindex_locked(self) -> None:
        from rag_inventory.documents import build_corpus

        corpus = build_corpus(self.pipeline.items, self.pipeline.documents)
        for chunks in self._chunks.values():
            corpus.extend(chunks)
        self.pipeline.retriever.index(corpus)

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(d) for d in self._preloaded] + [dict(d) for d in self._docs.values()]

    def get(self, doc_id: str) -> dict[str, Any] | None:
        with self._lock:
            for d in self._preloaded:
                if d["id"] == doc_id:
                    return dict(d)
            d = self._docs.get(doc_id)
            return None if d is None else dict(d)

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self._docs:
                return False
            self._docs.pop(doc_id)
            self._chunks.pop(doc_id, None)
            self._reindex_locked()
            return True
