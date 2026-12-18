"""Turn inventory records and text documents into LangChain Documents with metadata."""
from __future__ import annotations

import re

from langchain_core.documents import Document

from .data import InventoryItem


def item_to_document(item: InventoryItem) -> Document:
    price = format(item.unit_price, ".2f")
    text = (
        f"Item {item.item_id}: {item.name}. {item.description} "
        f"Category: {item.category}. Supplier: {item.supplier}. Warehouse: {item.warehouse}. "
        f"Stock status: {item.stock_status.replace('_', ' ')}. Unit price: " + "$" + price + ". "
        f"Quantity: {item.quantity}."
    ).strip()
    return Document(
        page_content=text,
        metadata={
            "source_id": item.item_id,
            "doc_type": "inventory_item",
            "item_id": item.item_id,
            "name": item.name,
            "category": item.category,
            "supplier": item.supplier,
            "warehouse": item.warehouse,
            "stock_status": item.stock_status,
            "unit_price": float(item.unit_price),
            "quantity": int(item.quantity),
            "reorder_level": int(item.reorder_level),
            "synthetic": item.is_synthetic,
        },
    )


def chunk_text(text: str, max_chars: int = 600, overlap_paragraphs: int = 0) -> list[str]:
    """Split a document into paragraph-aligned chunks of at most ~max_chars characters."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for p in paragraphs:
        # Very long paragraphs are split on sentence boundaries.
        pieces = [p] if len(p) <= max_chars else [s for s in re.split(r"(?<=[.!?])\s+", p) if s]
        for piece in pieces:
            if current and size + len(piece) + 1 > max_chars:
                chunks.append("\n\n".join(current))
                current = current[-overlap_paragraphs:] if overlap_paragraphs else []
                size = sum(len(c) + 1 for c in current)
            current.append(piece)
            size += len(piece) + 1
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def text_document_to_chunks(filename: str, text: str, max_chars: int = 600) -> list[Document]:
    chunks = chunk_text(text, max_chars=max_chars)
    synthetic = "synthetic" in filename.lower() or "synthetic" in text[:200].lower()
    return [
        Document(
            page_content=c,
            metadata={
                "source_id": f"DOC:{filename}#{i}",
                "doc_type": "document",
                "filename": filename,
                "chunk_index": i,
                "synthetic": synthetic,
            },
        )
        for i, c in enumerate(chunks)
    ]


def build_corpus(items: list[InventoryItem], documents: list[tuple[str, str]] | None = None) -> list[Document]:
    docs = [item_to_document(it) for it in items]
    for fname, text in documents or []:
        docs.extend(text_document_to_chunks(fname, text))
    return docs


def format_context(docs: list[Document]) -> str:
    """Render retrieved documents as a numbered, citable context block."""
    lines = []
    for d in docs:
        lines.append(f"[{d.metadata['source_id']}] {d.page_content}")
    return "\n".join(lines)
