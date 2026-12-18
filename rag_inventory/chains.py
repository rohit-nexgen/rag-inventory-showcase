"""LangChain prompt chains: grounded question answering with citations, and item categorization."""
from __future__ import annotations

import re

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from .documents import format_context

QA_SYSTEM = (
    "You are an inventory assistant. Answer the QUESTION using ONLY the CONTEXT below. "
    "Each context entry starts with a source id in square brackets. "
    "Cite the source id(s) you used in square brackets, e.g. [SYN-00001]. "
    "If the answer is not contained in the context, reply exactly: "
    "\"I don't know: the answer is not in the provided context.\" "
    "Do not use outside knowledge."
)

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", QA_SYSTEM),
    ("human", "CONTEXT:\n{context}\n\nQUESTION:\n{question}"),
])

SORT_SYSTEM = (
    "You classify inventory items into exactly one category. "
    "Reply with only the category name, chosen from the CATEGORIES list."
)

SORT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SORT_SYSTEM),
    ("human", "TASK: classify the inventory item into one category\nCATEGORIES:\n{categories}\n\nITEM:\n{item}"),
])

_CITATION_RE = re.compile(r"\[([^\]\n]+)\]")


def extract_citations(answer: str) -> list[str]:
    seen: list[str] = []
    for c in _CITATION_RE.findall(answer or ""):
        c = c.strip()
        if c and c not in seen:
            seen.append(c)
    return seen


def build_qa_chain(llm: BaseChatModel) -> Runnable:
    """LCEL chain: {context: [Document], question: str} -> {"answer", "citations", "context_ids"}."""

    def prepare(inputs: dict) -> dict:
        docs: list[Document] = list(inputs.get("context") or [])
        return {
            "context": format_context(docs) if docs else "(no relevant context retrieved)",
            "question": inputs["question"],
            "_ids": [d.metadata["source_id"] for d in docs],
        }

    generate = QA_PROMPT | llm | StrOutputParser()

    def run(p: dict) -> dict:
        answer = generate.invoke({"context": p["context"], "question": p["question"]}).strip()
        return {"answer": answer, "citations": extract_citations(answer), "context_ids": p["_ids"]}

    return RunnableLambda(prepare) | RunnableLambda(run)


def build_sort_chain(llm: BaseChatModel, categories: list[str]) -> Runnable:
    """LCEL chain: {"item": str} -> category string (normalized to a known category when possible)."""
    cats_text = "\n".join(f"- {c}" for c in categories)
    chain = SORT_PROMPT | llm | StrOutputParser()
    lookup = {c.lower(): c for c in categories}

    def run(inputs: dict) -> str:
        raw = chain.invoke({"categories": cats_text, "item": inputs["item"]}).strip().strip(".").strip()
        if raw.lower() in lookup:
            return lookup[raw.lower()]
        for c in categories:  # tolerate extra words around the category name
            if c.lower() in raw.lower():
                return c
        return raw

    return RunnableLambda(run)
