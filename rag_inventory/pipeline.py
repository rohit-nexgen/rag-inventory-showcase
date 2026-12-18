"""High-level RAG pipeline tying data loading, retrieval, chains and sorting together."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import SYNTHETIC_LABEL
from .chains import build_qa_chain, build_sort_chain
from .data import (
    InventoryItem, dataset_is_synthetic, load_inventory_csv, load_text_documents, resolve_inventory_path,
)
from .documents import build_corpus
from .llm import get_chat_model
from .retrieval import HybridRetriever, RetrievedDoc, SearchFilters
from .sorting import (
    KeywordRuleSorter, TfidfLogRegSorter, item_text_for_sorting, sort_inventory, split_items, tune_logreg_C,
)

DEFAULT_ALPHA = 0.5


@dataclass
class QAResponse:
    question: str
    answer: str
    citations: list[str]
    retrieved: list[RetrievedDoc]
    provider: str
    synthetic: bool
    filters: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": self.citations,
            "sources": [
                {"source_id": r.source_id, "rank": r.rank, "score": round(r.score, 4),
                 "text": r.document.page_content, "metadata": dict(r.document.metadata)}
                for r in self.retrieved
            ],
            "provider": self.provider,
            "synthetic_data": self.synthetic,
            "filters": self.filters,
        }


class InventoryRAGPipeline:
    def __init__(self, items: list[InventoryItem], documents: list[tuple[str, str]] | None = None,
                 provider: str = "local", alpha: float = DEFAULT_ALPHA, synthetic: bool | None = None,
                 fit_sorter: bool = True):
        self.items = items
        self.by_id = {it.item_id: it for it in items}
        self.documents = documents or []
        self.synthetic = dataset_is_synthetic(items) if synthetic is None else synthetic
        self.provider = provider
        self.retriever = HybridRetriever(alpha=alpha).index(build_corpus(items, self.documents))
        self.splits = split_items(items)
        self.sorter = None
        self.sorter_info: dict[str, Any] = {}
        if fit_sorter:
            self._fit_sorter()
        self.llm = get_chat_model(provider, sorter=self.sorter)
        self.qa_chain = build_qa_chain(self.llm)
        cats = sorted({it.category for it in items if it.category})
        self.categories = cats
        self.sort_chain = build_sort_chain(self.llm, cats)

    def _fit_sorter(self) -> None:
        train, dev = self.splits["train"], self.splits["dev"]
        if len({it.category for it in train if it.category}) < 2:
            self.sorter = KeywordRuleSorter().fit(train)
            self.sorter_info = {"sorter": "keyword_rules", "note": "fewer than 2 category labels in training data; using keyword rules"}
            return
        best_c, scores = tune_logreg_C(train, dev)
        self.sorter = TfidfLogRegSorter(C=best_c).fit(train)
        self.sorter_info = {
            "sorter": "tfidf_logreg", "C": best_c, "dev_accuracy_by_C": {str(k): v for k, v in scores.items()},
            "train_size": len(train), "dev_size": len(dev), "test_size": len(self.splits["test"]),
            "trained_on": "train split only; C tuned on dev split only",
        }

    @classmethod
    def from_csv(cls, csv_path: str | Path | None = None, docs_dir: str | Path | None = None,
                 provider: str = "local", alpha: float = DEFAULT_ALPHA) -> "InventoryRAGPipeline":
        path = resolve_inventory_path(csv_path)
        items = load_inventory_csv(path)
        docs = load_text_documents(docs_dir)
        pipe = cls(items, docs, provider=provider, alpha=alpha,
                   synthetic=dataset_is_synthetic(items, path))
        pipe.source_path = path
        return pipe

    # ------------------------------------------------------------------ QA
    def retrieve(self, question: str, k: int = 5, filters: dict | SearchFilters | None = None,
                 mode: str = "hybrid") -> list[RetrievedDoc]:
        return self.retriever.search(question, k=k, filters=filters, mode=mode)

    def exact_id_lookup(self, question: str, filters: dict | SearchFilters | None = None) -> RetrievedDoc | None:
        """If the question names an item id, fetch that item directly (metadata lookup)."""
        import re
        m = re.search(r"\b([A-Za-z]{2,5}-\d{3,})\b", question)
        if not m:
            return None
        wanted = m.group(1).upper()
        f = filters if isinstance(filters, SearchFilters) else SearchFilters.from_dict(filters)
        for d in self.retriever.documents:
            if d.metadata.get("doc_type") == "inventory_item" and d.metadata["item_id"].upper() == wanted:
                return RetrievedDoc(d, 1.0, 1.0, 0.0, 1) if f.matches(d.metadata) else None
        return None

    def ask(self, question: str, k: int = 5, filters: dict | SearchFilters | None = None) -> QAResponse:
        retrieved = self.retrieve(question, k=k, filters=filters)
        exact = self.exact_id_lookup(question, filters)
        if exact is not None:
            rest = [r for r in retrieved if r.source_id != exact.source_id]
            retrieved = [exact] + rest[: max(k - 1, 0)]
            for i, r in enumerate(retrieved, start=1):
                r.rank = i
        out = self.qa_chain.invoke({"context": [r.document for r in retrieved], "question": question})
        fdict = filters.__dict__ if isinstance(filters, SearchFilters) else dict(filters or {})
        return QAResponse(question, out["answer"], out["citations"], retrieved, self.provider, self.synthetic,
                          {k2: v for k2, v in fdict.items() if v is not None})

    # ------------------------------------------------------------------ sorting
    def categorize(self, text: str) -> str:
        """Categorize a free-text item description through the LangChain sorting chain."""
        return self.sort_chain.invoke({"item": text})

    def categorize_item(self, item: InventoryItem) -> str:
        return self.categorize(item_text_for_sorting(item))

    def sorted_inventory(self) -> dict[str, list[InventoryItem]]:
        return sort_inventory(self.items, self.sorter)

    def filter_sort(self, filters: dict | None = None, sort_by: str = "item_id", descending: bool = False,
                    limit: int | None = None):
        return self.retriever.filter_items(filters, sort_by=sort_by, descending=descending, limit=limit)

    def data_label(self) -> str:
        return SYNTHETIC_LABEL if self.synthetic else "external dataset (not labeled synthetic)"
