"""Offline hybrid retrieval: TF-IDF cosine similarity + BM25 keyword scoring, with metadata filters.

Everything is local and deterministic: no model downloads, no network, no API keys.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
from langchain_core.documents import Document
from sklearn.feature_extraction.text import TfidfVectorizer

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "of", "for", "to", "in", "on", "at", "and", "or",
    "what", "which", "who", "whom", "how", "do", "does", "did", "can", "i", "we", "you", "it", "its",
    "me", "my", "our", "please", "tell", "show", "give", "list", "find", "there", "any", "be", "with",
    "by", "from", "that", "this", "have", "has", "much", "many",
}


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks


@dataclass
class SearchFilters:
    category: str | None = None
    supplier: str | None = None
    warehouse: str | None = None
    stock_status: str | None = None
    min_price: float | None = None
    max_price: float | None = None
    doc_type: str | None = None  # "inventory_item" or "document"

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "SearchFilters":
        d = dict(d or {})
        if d.get("in_stock") is True and "stock_status" not in d:
            d["stock_status"] = "available"  # in_stock or low_stock
        d.pop("in_stock", None)
        if "price_min" in d:
            d.setdefault("min_price", d.pop("price_min"))
        if "price_max" in d:
            d.setdefault("max_price", d.pop("price_max"))
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__ and v is not None}
        return cls(**known)

    def is_empty(self) -> bool:
        return all(getattr(self, f) is None for f in self.__dataclass_fields__)

    def matches(self, meta: dict[str, Any]) -> bool:
        def eq(a, b):
            return str(a).strip().lower() == str(b).strip().lower()

        is_item = meta.get("doc_type") == "inventory_item"
        if self.doc_type and not eq(meta.get("doc_type"), self.doc_type):
            return False
        for f in ("category", "supplier", "warehouse"):
            want = getattr(self, f)
            if want is not None and (not is_item or not eq(meta.get(f), want)):
                return False
        if self.stock_status is not None:
            if not is_item:
                return False
            if self.stock_status == "available":
                if meta.get("stock_status") not in {"in_stock", "low_stock"}:
                    return False
            elif not eq(meta.get("stock_status"), self.stock_status):
                return False
        if self.min_price is not None and (not is_item or meta.get("unit_price", 0.0) < self.min_price):
            return False
        if self.max_price is not None and (not is_item or meta.get("unit_price", 0.0) > self.max_price):
            return False
        return True


@dataclass
class RetrievedDoc:
    document: Document
    score: float
    vector_score: float
    keyword_score: float
    rank: int = 0

    @property
    def source_id(self) -> str:
        return self.document.metadata["source_id"]


class BM25:
    """Minimal BM25 (Okapi) implementation over tokenized documents."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(corpus_tokens)
        self.doc_len = np.array([len(t) for t in corpus_tokens], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if self.n else 0.0
        self.tf: list[Counter] = [Counter(t) for t in corpus_tokens]
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        self.idf = {t: math.log(1 + (self.n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.postings: dict[str, list[int]] = {}
        for i, c in enumerate(self.tf):
            for t in c:
                self.postings.setdefault(t, []).append(i)

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        out = np.zeros(self.n)
        for t in query_tokens:
            if t not in self.postings:
                continue
            idf = self.idf[t]
            for i in self.postings[t]:
                f = self.tf[i][t]
                denom = f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / (self.avgdl or 1.0))
                out[i] += idf * f * (self.k1 + 1) / denom
        return out


class HybridRetriever:
    """Hybrid vector (TF-IDF cosine) + keyword (BM25) retriever with metadata filtering.

    score = alpha * cosine + (1 - alpha) * normalized_bm25
    alpha=1.0 is pure vector, alpha=0.0 is pure keyword.
    """

    def __init__(self, alpha: float = 0.5):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = alpha
        self.documents: list[Document] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        self.bm25: BM25 | None = None

    def index(self, documents: list[Document]) -> "HybridRetriever":
        self.documents = list(documents)
        texts = [d.page_content for d in self.documents]
        self.vectorizer = TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b",  # split on hyphens so "SYN-00001" matches id tokens
            norm="l2",
        )
        self.matrix = self.vectorizer.fit_transform(texts)
        self.bm25 = BM25([tokenize(t, drop_stopwords=False) for t in texts])
        return self

    def _candidate_mask(self, filters: SearchFilters | None) -> np.ndarray:
        if filters is None or filters.is_empty():
            return np.ones(len(self.documents), dtype=bool)
        return np.array([filters.matches(d.metadata) for d in self.documents], dtype=bool)

    def search(
        self,
        query: str,
        k: int = 5,
        filters: SearchFilters | dict | None = None,
        mode: str = "hybrid",
    ) -> list[RetrievedDoc]:
        if self.vectorizer is None:
            raise RuntimeError("index() must be called before search()")
        if isinstance(filters, dict) or filters is None:
            filters = SearchFilters.from_dict(filters)
        mask = self._candidate_mask(filters)
        if not mask.any():
            return []
        qv = self.vectorizer.transform([query])
        vec = (self.matrix @ qv.T).toarray().ravel()
        kw = self.bm25.scores(tokenize(query, drop_stopwords=False))
        kw_norm = kw / kw.max() if kw.max() > 0 else kw
        if mode == "vector":
            score = vec
        elif mode == "keyword":
            score = kw_norm
        elif mode == "hybrid":
            score = self.alpha * vec + (1 - self.alpha) * kw_norm
        else:
            raise ValueError(f"unknown mode {mode!r}")
        score = np.where(mask, score, -np.inf)
        order = np.lexsort((np.arange(len(score)), -score))  # stable: ties keep index order
        results = []
        for idx in order[:k]:
            if not np.isfinite(score[idx]) or score[idx] <= 0:
                break
            results.append(
                RetrievedDoc(self.documents[idx], float(score[idx]), float(vec[idx]), float(kw[idx]), len(results) + 1)
            )
        return results

    def filter_items(self, filters: SearchFilters | dict | None, sort_by: str = "item_id",
                     descending: bool = False, limit: int | None = None) -> list[Document]:
        """Metadata-only sorting: return inventory items matching filters, ordered by a field."""
        if isinstance(filters, dict) or filters is None:
            filters = SearchFilters.from_dict(filters)
        f = SearchFilters(**{**filters.__dict__, "doc_type": "inventory_item"})
        docs = [d for d in self.documents if f.matches(d.metadata)]
        docs.sort(key=lambda d: (d.metadata.get(sort_by) is None, d.metadata.get(sort_by)), reverse=descending)
        return docs[:limit] if limit else docs


class SklearnTfidfEmbeddings:
    """LangChain-compatible Embeddings wrapper around a fitted TF-IDF vectorizer (offline)."""

    def __init__(self, vectorizer: TfidfVectorizer):
        self.vectorizer = vectorizer

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.vectorizer.transform(texts).toarray().astype(float).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
