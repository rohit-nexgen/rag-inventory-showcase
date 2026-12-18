"""Chat models for the LangChain prompt chains.

* ``LocalExtractiveChatModel``: deterministic, offline model implementing LangChain's
  ``BaseChatModel``. It reads the grounded prompt, extracts facts from the cited context
  lines, and answers with citations. It is NOT an LLM; answers are extractive templates.
* ``get_chat_model``: returns the local model by default. The OpenAI path (langchain-openai)
  is used only when the caller passes provider="openai" AND OPENAI_API_KEY is set.
"""
from __future__ import annotations

import os
import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict

NOT_IN_CONTEXT = "I don't know: the answer is not in the provided context."

_CITED_LINE = re.compile(r"^\[([^\]\n]+)\]\s*(.*)" + "$")


def parse_prompt(text: str) -> dict[str, str]:
    """Extract CONTEXT / QUESTION / ITEM / CATEGORIES / TASK sections from a rendered prompt."""
    sections: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        m = re.match(r"^(CONTEXT|QUESTION|ITEM|CATEGORIES|TASK):\s*(.*)" + "$", line.strip())
        if m:
            current = m.group(1)
            sections.setdefault(current, [])
            if m.group(2):
                sections[current].append(m.group(2))
            continue
        if current:
            sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def parse_context(context: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for line in context.splitlines():
        m = _CITED_LINE.match(line.strip())
        if m:
            entries.append((m.group(1).strip(), m.group(2).strip()))
        elif entries and line.strip():
            sid, body = entries[-1]
            entries[-1] = (sid, body + " " + line.strip())
    return entries


_FIELD_PATTERNS = {
    "price": r"\b(price|cost|costs|how much)\b",
    "supplier": r"\b(supplier|supplies|supplied|vendor)\b",
    "stock": r"\b(stock|available|availability|quantity|units)\b",
    "category": r"\b(category|categories)\b",
    "warehouse": r"\b(warehouse|stored|location|located)\b",
}


def _field_value(body: str, fieldname: str) -> str | None:
    patterns = {
        "price": r"Unit price:\s*(\$[0-9.,]+)",
        "supplier": r"Supplier:\s*([^.]+)\.",
        "stock": r"Stock status:\s*([^.]+)\..*?Quantity:\s*(\d+)",
        "category": r"Category:\s*([^.]+)\.",
        "warehouse": r"Warehouse:\s*([^.]+)\.",
    }
    m = re.search(patterns[fieldname], body)
    if not m:
        return None
    if fieldname == "stock":
        return f"{m.group(1).strip()} (quantity {m.group(2)})"
    return m.group(1).strip().rstrip(".")


def _name_of(body: str) -> str:
    name = body.split(". ", 1)[0].strip()
    return re.sub(r"^Item\s+\S+:\s*", "", name)


class LocalExtractiveChatModel(BaseChatModel):
    """Deterministic offline stand-in for an LLM, compatible with LangChain chains."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    sorter: Any = None  # optional object with predict_one(text) for the sorting task

    @property
    def _llm_type(self) -> str:
        return "local-extractive-deterministic"

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any) -> ChatResult:
        text = "\n".join(str(m.content) for m in messages)
        answer = self._answer(text)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])

    # ------------------------------------------------------------------ logic
    def _answer(self, text: str) -> str:
        parts = parse_prompt(text)
        task = parts.get("TASK", "").lower()
        if task.startswith("classify") or ("ITEM" in parts and "CATEGORIES" in parts):
            return self._classify(parts)
        return self._qa(parts)

    def _classify(self, parts: dict[str, str]) -> str:
        item = parts.get("ITEM", "")
        cats = [c.strip() for c in re.split(r"[,\n]", parts.get("CATEGORIES", "")) if c.strip()]
        if self.sorter is not None:
            return self.sorter.predict_one(item)
        words = set(re.findall(r"[a-z]+", item.lower()))
        return max(cats, key=lambda c: len(words & set(re.findall(r"[a-z]+", c.lower()))), default="Uncategorized")

    def _qa(self, parts: dict[str, str]) -> str:
        question = parts.get("QUESTION", "")
        entries = parse_context(parts.get("CONTEXT", ""))
        if not entries or not question:
            return NOT_IN_CONTEXT
        q = question.lower()
        item_entries = [(sid, body) for sid, body in entries if not sid.startswith("DOC:")]
        doc_entries = [(sid, body) for sid, body in entries if sid.startswith("DOC:")]

        # 1) Item lookup by item id mentioned in the question.
        target = None
        id_match = re.search(r"\b([A-Za-z]{2,5}-\d{3,})\b", question)
        if id_match:
            wanted = id_match.group(1).upper()
            for sid, body in item_entries:
                if sid.upper() == wanted:
                    target = (sid, body)
                    break
            if target is None:
                return NOT_IN_CONTEXT

        # 2) Item lookup by exact item name mentioned in the question.
        if target is None:
            named = [(sid, body) for sid, body in item_entries if _name_of(body).lower() in q]
            if named:
                target = named[0]
            elif _asks_specific_attribute(q):
                # Specific-item question whose named item is not present in the context.
                candidate = _extract_named_phrase(question)
                # Only treat it as a named-item lookup if the phrase looks like a product name
                # (contains a capitalized word or a model code), not e.g. "stock items be reordered".
                looks_named = bool(candidate) and bool(re.search(r"\b[A-Z][a-z]+|\bM\d{2,}", candidate))
                if looks_named and not any(candidate.lower() in b.lower() for _, b in entries):
                    return NOT_IN_CONTEXT

        if target is not None:
            sid, body = target
            name = _name_of(body)
            if _UNKNOWN_ATTR.search(q):
                return NOT_IN_CONTEXT
            for fieldname, pat in _FIELD_PATTERNS.items():
                if re.search(pat, q):
                    val = _field_value(body, fieldname)
                    if val is None:
                        return NOT_IN_CONTEXT
                    label = {"price": "unit price", "supplier": "supplier", "stock": "stock status",
                             "category": "category", "warehouse": "warehouse"}[fieldname]
                    return f"The {label} of {name} is {val}. [{sid}]"
            return f"{body} [{sid}]"

        if _UNKNOWN_ATTR.search(q):
            return NOT_IN_CONTEXT

        # 3) Document question: best-matching sentence from retrieved document chunks.
        if doc_entries and (_looks_like_doc_question(q) or not item_entries):
            best = _best_sentence(question, doc_entries)
            if best is not None:
                sid, sent = best
                return f"{sent} [{sid}]"
            if not item_entries:
                return NOT_IN_CONTEXT

        # 4) Listing question over retrieved items.
        if item_entries and _content_overlap(question, item_entries):
            listed = "; ".join(f"{_name_of(b)} [{sid}]" for sid, b in item_entries[:5])
            return f"Matching inventory items include: {listed}."

        best = _best_sentence(question, doc_entries)
        if best is not None:
            return f"{best[1]} [{best[0]}]"
        return NOT_IN_CONTEXT


def _asks_specific_attribute(q: str) -> bool:
    return any(re.search(p, q) for p in _FIELD_PATTERNS.values())


def _extract_named_phrase(question: str) -> str | None:
    m = re.search(r"\b(?:of|for)\s+(?:the\s+)?(.+?)(?:\?|$)", question)
    if m:
        return m.group(1).strip().rstrip(".")
    m = re.search(r"\b(?:does|is)\s+(?:the\s+)?(.+?)\s+(?:cost|supplied|in stock|stored)", question)
    return m.group(1).strip() if m else None


_UNKNOWN_ATTR = re.compile(
    r"\b(warranty|warranties|weight|expiry|expiration|rating|reviews?|country of origin|dimensions?|"
    r"serial number|ceo|chief executive|owner|founder|revenue|profit|address|phone number)\b"
)

_STOP = {"what", "which", "who", "is", "are", "the", "of", "for", "a", "an", "in", "on", "to", "does",
         "do", "how", "much", "many", "and", "items", "item", "inventory", "list", "show", "find", "me"}


def _terms(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 2}


def _content_overlap(question: str, entries: list[tuple[str, str]]) -> bool:
    qt = _terms(question)
    if not qt:
        return False
    body = " ".join(b for _, b in entries)
    return len(qt & _terms(body)) / len(qt) >= 0.5


def _looks_like_doc_question(q: str) -> bool:
    return bool(re.search(r"\b(policy|lead time|returns?|returned|damaged|discount|reorder|reordered|"
                          r"review|days|hours|within|stored|shelving|zones?)\b", q))


def _best_sentence(question: str, doc_entries: list[tuple[str, str]]) -> tuple[str, str] | None:
    qt = _terms(question)
    if not qt or not doc_entries:
        return None
    best, best_score = None, 0.0
    for sid, body in doc_entries:
        for sent in re.split(r"(?<=[.!?])\s+", body.replace("\n", " ")):
            sent = sent.strip()
            if not sent or sent.startswith("#") or "synthetic demo content" in sent.lower():
                continue
            st = _terms(sent)
            if not st:
                continue
            score = len(qt & st) / len(qt)
            if score > best_score:
                best, best_score = (sid, sent), score
    if best is not None and best_score >= 0.5:
        return best
    return None


class ProviderError(RuntimeError):
    pass


def get_chat_model(provider: str = "local", sorter: Any = None, openai_model: str = "gpt-4o-mini") -> BaseChatModel:
    """Return a chat model. Default is the offline local model.

    OpenAI is used ONLY if provider == "openai" (explicit opt-in) and OPENAI_API_KEY is set.
    """
    provider = (provider or "local").lower()
    if provider == "local":
        return LocalExtractiveChatModel(sorter=sorter)
    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise ProviderError("provider=openai requires OPENAI_API_KEY to be set.")
        try:
            from langchain_openai import ChatOpenAI  # optional dependency
        except ImportError as exc:
            raise ProviderError("provider=openai requires the optional package langchain-openai "
                                "(pip install -r requirements-langmind-openai.txt).") from exc
        return ChatOpenAI(model=openai_model, temperature=0)
    raise ProviderError(f"unknown provider {provider!r}; choose 'local' or 'openai'")
