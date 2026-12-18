"""Automated sorting / categorization of inventory items.

Two offline methods:
* ``KeywordRuleSorter``: transparent rules built ONLY from category names and product-type
  phrases of the synthetic generator (no item labels used).
* ``TfidfLogRegSorter``: TF-IDF + multinomial logistic regression trained on a TRAIN split.

``split_items`` produces disjoint train / dev / test partitions by a stable hash of item_id,
so the test split used for evaluation is never seen during training or tuning.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .data import CATEGORIES, InventoryItem


def split_bucket(item_id: str, seed: int = 7) -> float:
    h = hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def split_items(items: list[InventoryItem], seed: int = 7,
                train: float = 0.6, dev: float = 0.2) -> dict[str, list[InventoryItem]]:
    """Deterministic, disjoint split into train / dev / test."""
    out: dict[str, list[InventoryItem]] = {"train": [], "dev": [], "test": []}
    for it in items:
        b = split_bucket(it.item_id, seed)
        if b < train:
            out["train"].append(it)
        elif b < train + dev:
            out["dev"].append(it)
        else:
            out["test"].append(it)
    return out


def item_text_for_sorting(item: InventoryItem) -> str:
    """Only name + description: the existing category label is never given to the sorter."""
    return f"{item.name}. {item.description}"


class KeywordRuleSorter:
    name = "keyword_rules"

    def __init__(self, categories: dict[str, dict] | None = None):
        categories = categories or CATEGORIES
        self.rules: dict[str, list[str]] = {}
        for cat, spec in categories.items():
            self.rules[cat] = [cat.lower()] + [p.lower() for p in spec["products"]]

    def fit(self, items: list[InventoryItem]) -> "KeywordRuleSorter":
        return self

    def predict_one(self, text: str) -> str:
        t = text.lower()
        scores = {c: sum(len(p) for p in ph if p in t) for c, ph in self.rules.items()}
        best = max(scores, key=lambda c: scores[c])
        return best if scores[best] > 0 else "Uncategorized"

    def predict(self, texts: list[str]) -> list[str]:
        return [self.predict_one(t) for t in texts]


def _lr_uses_alpha() -> bool:
    try:
        import inspect
        import sklearn
        major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
        return (major, minor) >= (1, 10) and "alpha" in inspect.signature(LogisticRegression.__init__).parameters
    except Exception:  # pragma: no cover
        return False


class TfidfLogRegSorter:
    name = "tfidf_logreg"

    def __init__(self, C: float = 1.0):
        self.C = C
        # scikit-learn >= 1.10 deprecated C in favour of alpha = 1/C.
        lr = LogisticRegression(alpha=1.0 / C, max_iter=2000) if _lr_uses_alpha() else \
            LogisticRegression(C=C, max_iter=2000)
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", lr),
        ])
        self.fitted = False

    def fit(self, items: list[InventoryItem]) -> "TfidfLogRegSorter":
        labeled = [it for it in items if it.category]
        self.pipeline.fit([item_text_for_sorting(it) for it in labeled], [it.category for it in labeled])
        self.fitted = True
        return self

    def predict(self, texts: list[str]) -> list[str]:
        if not self.fitted:
            raise RuntimeError("sorter is not fitted")
        return list(self.pipeline.predict(texts))

    def predict_one(self, text: str) -> str:
        return self.predict([text])[0]


def accuracy(y_true: list[str], y_pred: list[str]) -> float:
    if not y_true:
        return 0.0
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    f1s = []
    for lab in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == lab and b == lab)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != lab and b == lab)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == lab and b != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def tune_logreg_C(train_items: list[InventoryItem], dev_items: list[InventoryItem],
                  grid: tuple[float, ...] = (0.1, 1.0, 10.0)) -> tuple[float, dict[float, float]]:
    """Pick C using the DEV split only."""
    dev_y = [it.category for it in dev_items]
    scores: dict[float, float] = {}
    for C in grid:
        m = TfidfLogRegSorter(C=C).fit(train_items)
        scores[C] = accuracy(dev_y, m.predict([item_text_for_sorting(it) for it in dev_items])) if dev_items else 0.0
    best = max(grid, key=lambda c: (scores[c], -abs(c - 1.0)))
    return best, scores


def sort_inventory(items: list[InventoryItem], sorter) -> dict[str, list[InventoryItem]]:
    """Group items by predicted category (automated sorting)."""
    preds = sorter.predict([item_text_for_sorting(it) for it in items])
    groups: dict[str, list[InventoryItem]] = defaultdict(list)
    for it, p in zip(items, preds):
        groups[p].append(it)
    return dict(sorted(groups.items()))
