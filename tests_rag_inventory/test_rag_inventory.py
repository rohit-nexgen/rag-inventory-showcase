"""Offline tests for rag_inventory (LangMind). Run from the project root:
    python -m pytest tests_rag_inventory
"""
from __future__ import annotations

import json
import os
import re
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag_inventory import data  # noqa: E402
from rag_inventory.chains import extract_citations  # noqa: E402
from rag_inventory.data import load_inventory_csv, write_synthetic_dataset  # noqa: E402
from rag_inventory.documents import chunk_text  # noqa: E402
from rag_inventory.evaluation import (  # noqa: E402
    build_question_set, dedupe_questions, normalize_question, run_evaluation,
)
from rag_inventory.llm import NOT_IN_CONTEXT, ProviderError, get_chat_model  # noqa: E402
from rag_inventory.pipeline import InventoryRAGPipeline  # noqa: E402
from rag_inventory.retrieval import HybridRetriever, SearchFilters  # noqa: E402
from rag_inventory.sorting import split_items  # noqa: E402


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Fail any test that tries to open a network connection."""
    def guard(*a, **k):
        raise AssertionError("network access attempted during offline tests")
    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket, "create_connection", guard)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture(scope="module")
def pipe():
    return InventoryRAGPipeline.from_csv(provider="local")


# ------------------------------------------------------------------ data
def test_synthetic_dataset_has_5000_plus_items_and_is_labeled():
    path = write_synthetic_dataset()
    assert "synthetic" in path.name
    assert path.read_text(encoding="utf-8").splitlines()[0].startswith("# SYNTHETIC DATA")
    items = load_inventory_csv(path)
    assert len(items) >= 5000
    assert all(it.data_source == "synthetic" and it.is_synthetic for it in items)
    assert "data_source" in path.read_text(encoding="utf-8").splitlines()[1]


def test_external_csv_with_alias_columns(tmp_path):
    p = tmp_path / "external.csv"
    p.write_text("SKU,Product Name,Vendor,Qty,Price,Category\n"
                 "A-1,Blue Widget,Acme,5,9.5,Widgets\n"
                 "A-2,Red Gadget,Globex,0,3,Gadgets\n", encoding="utf-8")
    items = load_inventory_csv(p)
    assert [i.item_id for i in items] == ["A-1", "A-2"]
    assert items[0].supplier == "Acme" and items[0].unit_price == 9.5
    assert items[1].stock_status == "out_of_stock"
    pipe = InventoryRAGPipeline(items, [], provider="local")
    assert pipe.synthetic is False
    r = pipe.ask("Which supplier supplies the Blue Widget?")
    assert "Acme" in r.answer


def test_chunking_long_document():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(10))
    chunks = chunk_text(text, max_chars=300)
    assert len(chunks) > 1
    assert all(len(c) <= 320 for c in chunks)


# ------------------------------------------------------------------ retrieval
def test_retrieval_finds_named_item(pipe):
    res = pipe.retrieve("Compact Mechanical Keyboard Large M350", k=3)
    assert res[0].source_id == "SYN-00001"


def test_metadata_filters(pipe):
    f = {"category": "Tools", "stock_status": "out_of_stock", "max_price": 100}
    docs = pipe.filter_sort(f)
    assert docs
    for d in docs:
        m = d.metadata
        assert m["category"] == "Tools" and m["stock_status"] == "out_of_stock" and m["unit_price"] <= 100
    res = pipe.retrieve("drill", k=5, filters={"supplier": "Ironvale Trading", "warehouse": "WH-North"})
    for r in res:
        assert r.document.metadata["supplier"] == "Ironvale Trading"
        assert r.document.metadata["warehouse"] == "WH-North"
    prices = [d.metadata["unit_price"] for d in pipe.filter_sort({"category": "Lighting"}, "unit_price", True, 5)]
    assert prices == sorted(prices, reverse=True)


def test_hybrid_modes(pipe):
    for mode in ("hybrid", "vector", "keyword"):
        res = pipe.retriever.search("safety gloves", k=5, mode=mode)
        assert res and all("safety gloves" in r.document.metadata.get("name", "").lower() for r in res[:3])
    with pytest.raises(ValueError):
        HybridRetriever(alpha=1.5)


def test_exact_id_lookup_respects_filters(pipe):
    r = pipe.ask("What is the unit price of SYN-00001?")
    assert r.retrieved[0].source_id == "SYN-00001"
    assert "[SYN-00001]" in r.answer


# ------------------------------------------------------------------ chains
def test_qa_chain_answers_with_citation(pipe):
    r = pipe.ask("Which supplier supplies the Compact Mechanical Keyboard Large M350?")
    assert "Ironvale Trading" in r.answer
    assert r.citations == ["SYN-00001"]


def test_qa_says_when_not_in_context(pipe):
    for q in ["What is the price of Quantum Flux Capacitor Deluxe?",
              "What is the warranty period for item SYN-00003?",
              "What is the capital of France?"]:
        r = pipe.ask(q)
        assert NOT_IN_CONTEXT in r.answer, q
        assert r.citations == []


def test_document_question(pipe):
    r = pipe.ask("What is the standard supplier lead time?")
    assert "7 calendar days" in r.answer
    assert any(c.startswith("DOC:synthetic_supplier_terms") for c in r.citations)


def test_citations_always_reference_retrieved(pipe):
    for q in ["List safety gloves", "What is the stock status of SYN-00002?", "Where is SYN-00005 stored?"]:
        r = pipe.ask(q)
        ids = {x.source_id for x in r.retrieved}
        assert set(r.citations) <= ids


def test_extract_citations():
    assert extract_citations("a [X-1] b [DOC:f.md#0] [X-1]") == ["X-1", "DOC:f.md#0"]


def test_sorting_chain(pipe):
    assert pipe.categorize("Heavy-Duty Claw Hammer Red M200") == "Tools"
    assert pipe.categorize("Eco Bubble Wrap Roll Blue M410") == "Packaging"
    groups = pipe.sorted_inventory()
    assert sum(len(v) for v in groups.values()) == len(pipe.items)


def test_langchain_chain_structure(pipe):
    from langchain_core.runnables import Runnable
    assert isinstance(pipe.qa_chain, Runnable) and isinstance(pipe.sort_chain, Runnable)


# ------------------------------------------------------------------ providers
def test_default_provider_is_local_even_with_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    m = get_chat_model()
    assert m._llm_type == "local-extractive-deterministic"


def test_openai_requires_explicit_flag_and_key():
    with pytest.raises(ProviderError):
        get_chat_model("openai")  # no key


def test_openai_with_key_but_without_package_errors_without_network(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    try:
        import langchain_openai  # noqa: F401
        pytest.skip("langchain-openai installed; not exercising to avoid any paid call")
    except ImportError:
        with pytest.raises(ProviderError, match="langchain-openai"):
            get_chat_model("openai")


# ------------------------------------------------------------------ splits & evaluation leakage
def test_item_splits_are_disjoint(pipe):
    s = split_items(pipe.items)
    ids = {k: {i.item_id for i in v} for k, v in s.items()}
    assert not ids["train"] & ids["test"] and not ids["dev"] & ids["test"] and not ids["train"] & ids["dev"]
    assert sum(len(v) for v in ids.values()) == len(pipe.items)


def test_dev_and_test_questions_do_not_overlap_and_have_no_duplicates(pipe):
    dev = build_question_set(pipe, "dev", 60, 6, 12, seed=101)
    test = build_question_set(pipe, "test", 150, 12, 30, seed=202)
    dev_keys = [normalize_question(q["question"]) for q in dev]
    test_keys = [normalize_question(q["question"]) for q in test]
    assert len(dev_keys) == len(set(dev_keys)), "duplicate question text within dev"
    assert len(test_keys) == len(set(test_keys)), "duplicate question text within test"
    assert not set(dev_keys) & set(test_keys), "question text shared by dev and test"


def test_normalize_and_dedupe():
    assert normalize_question("  What  IS\tthe? ") == "what is the?"
    qs = [{"question": "A b"}, {"question": "a  B"}, {"question": "c"}]
    assert len(dedupe_questions(qs)) == 2


def test_evaluation_report_written_and_leak_free(tmp_path, pipe):
    rep = run_evaluation(pipe, report_dir=tmp_path)
    for name in ["evaluation_report.json", "evaluation_summary.md",
                 "evaluation_questions_dev_synthetic.jsonl", "evaluation_questions_test_synthetic.jsonl"]:
        assert (tmp_path / name).exists(), name
    assert rep["question_overlap_dev_test"] == 0
    assert rep["duplicate_questions_within_dev"] == 0 and rep["duplicate_questions_within_test"] == 0
    loaded = json.loads((tmp_path / "evaluation_report.json").read_text())
    assert loaded["question_overlap_dev_test"] == 0
    assert "overlap with dev questions: 0" in (tmp_path / "evaluation_summary.md").read_text()
    h = rep["retrieval_test"]["hybrid"]
    for key in ("hit_rate@5", "recall@5", "mrr"):
        assert 0.0 <= h[key] <= 1.0
    assert rep["sorting_test"]["leakage_check"] == {"train_test_overlap": 0, "dev_test_overlap": 0}


# ------------------------------------------------------------------ CLI
def test_cli_ask_json(capsys):
    from rag_inventory.cli import main
    assert main(["ask", "What is the unit price of SYN-00001?", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["citations"] == ["SYN-00001"] and out["synthetic_data"] is True


def test_cli_openai_without_key_fails_cleanly(capsys):
    from rag_inventory.cli import main
    assert main(["ask", "hello there", "--provider", "openai"]) == 2


# ------------------------------------------------------------------ document store
def test_document_store_ingest_and_retrieve(pipe):
    from rag_inventory.docstore import PipelineDocumentStore
    store = PipelineDocumentStore(pipe)
    before = len(pipe.retriever.documents)
    rec = store.ingest("notes.txt", b"Synthetic note. The loading dock closes at 9 pm on Fridays.")
    assert rec["id"].startswith("doc-") and rec["chunks"] >= 1
    assert len(pipe.retriever.documents) > before
    res = pipe.retrieve("When does the loading dock close on Fridays?", k=3)
    assert any(r.document.metadata.get("document_id") == rec["id"] for r in res)
    assert store.delete(rec["id"]) is True
    assert len(pipe.retriever.documents) == before
    with pytest.raises(ValueError):
        store.ingest("bad.exe", b"x")


# ------------------------------------------------------------------ API discovery (PyAPI backend), if present
def test_api_discovery_finds_langmind_components():
    api_dir = ROOT / "api"
    if not (api_dir / "inventory_api" / "integrations.py").exists():
        pytest.skip("backend API not present")
    pytest.importorskip("fastapi")
    sys.path.insert(0, str(api_dir))
    try:
        from inventory_api import integrations
        from inventory_api.config import Settings
        comps = integrations.build_components(Settings())
    finally:
        sys.path.remove(str(api_dir))
    notes = " | ".join(comps.notes)
    assert "rag_inventory" in comps.answerer.backend or "rag_inventory" in notes, notes
    assert "rag_inventory" in comps.documents.backend or "LangMind" in notes, notes
    import asyncio
    res = asyncio.run(comps.answerer.answer("What is the unit price of SYN-00001?", 5, {}))
    assert "219.13" in res.answer
    assert res.llm_generated is False
