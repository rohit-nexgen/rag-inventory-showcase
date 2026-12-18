from __future__ import annotations

import importlib
import os
import stat
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from conftest import API_DIR, TEST_KEY
from inventory_api.config import Settings
from inventory_api.fallback import FallbackInventoryRepository, generate_sample_inventory
from inventory_api.interfaces import InventoryQuery
from inventory_api.main import create_app
from inventory_api.rate_limit import SlidingWindowRateLimiter


def test_generated_sample_has_over_5000_items():
    assert len(generate_sample_inventory()) >= 5000


def test_fallback_repository_sort_and_page():
    repo = FallbackInventoryRepository()
    page = repo.list_items(InventoryQuery(sort_by="quantity", sort_order="asc", page_size=5))
    q = [i["quantity"] for i in page.items]
    assert q == sorted(q) and len(q) == 5
    assert repo.get_item(page.items[0]["sku"]) is not None


def test_fallback_mode_runs_when_integrations_disabled(monkeypatch):
    monkeypatch.setenv("RAG_DISABLE_FALLBACK", "")
    monkeypatch.setenv("RAG_QA_PROVIDER", "does.not.exist:answer")
    monkeypatch.setenv("RAG_INVENTORY_PROVIDER", "does.not.exist:repo")
    import inventory_api.integrations as integ

    monkeypatch.setattr(integ, "QA_MODULES", [])
    monkeypatch.setattr(integ, "REPO_MODULES", [])
    monkeypatch.setattr(integ, "DOC_MODULES", [])
    monkeypatch.setattr(integ, "_import", lambda name: None)
    app = create_app(Settings(api_keys={TEST_KEY}))
    c = TestClient(app)
    health = c.get("/health").json()
    assert health["components"]["qa"] == "local_fallback"
    body = c.post("/api/v1/ask", json={"question": "How many Lighting items are there?"},
                  headers={"X-API-Key": TEST_KEY}).json()
    assert body["llm_generated"] is False
    assert body["backend"] == "local_fallback"
    assert "not LLM output" in body["answer"]
    up = c.post("/api/v1/documents", files={"file": ("n.txt", b"hello world", "text/plain")},
                headers={"X-API-Key": TEST_KEY})
    assert up.status_code == 201


def test_sliding_window_resets_after_window():
    rl = SlidingWindowRateLimiter(window_seconds=10)
    assert rl.check("a", 1, now=0).allowed
    res = rl.check("a", 1, now=1)
    assert not res.allowed and res.retry_after == 9
    assert rl.check("a", 1, now=10.5).allowed


def test_keys_loaded_from_file_outside_repo(tmp_path, monkeypatch):
    kf = tmp_path / "api_keys"
    kf.write_text("# demo\nfile-key-123\n\n")
    monkeypatch.setenv("RAG_API_KEYS_FILE", str(kf))
    monkeypatch.delenv("RAG_API_KEYS", raising=False)
    assert "file-key-123" in Settings.from_env().api_keys


def test_generate_demo_key_script(tmp_path):
    kf = tmp_path / "keys" / "api_keys"
    script = API_DIR / "scripts" / "generate_demo_key.py"
    out = subprocess.run([sys.executable, str(script), "--file", str(kf)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    keys = [ln for ln in kf.read_text().splitlines() if ln and not ln.startswith("#")]
    assert len(keys) == 1 and keys[0].startswith("demo_")
    assert stat.S_IMODE(kf.stat().st_mode) == 0o600

    repo_root = API_DIR.parent
    bad = subprocess.run([sys.executable, str(script), "--file", str(repo_root / "api_keys")],
                         capture_output=True, text=True)
    assert bad.returncode != 0
    assert not (repo_root / "api_keys").exists()
