from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from conftest import OTHER_KEY, TEST_KEY, make_settings
from inventory_api.main import create_app

PROTECTED = [
    ("get", "/api/v1/inventory"),
    ("get", "/api/v1/inventory/categories"),
    ("get", "/api/v1/inventory/SYN-00001"),
    ("get", "/api/v1/documents"),
    ("get", "/api/v1/documents/doc-x"),
    ("delete", "/api/v1/documents/doc-x"),
]


def assert_error(resp, status, code):
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str)
    assert "request_id" in body


# ---------------------------------------------------------------- health / docs
def test_health_no_auth(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert set(body["components"]) == {"inventory", "qa", "documents"}
    assert "X-Request-ID" in r.headers


def test_openapi_docs_available(client):
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()
    for path in ["/health", "/api/v1/inventory", "/api/v1/inventory/{item_id}", "/api/v1/ask", "/api/v1/documents"]:
        assert path in spec["paths"]
    assert "APIKeyHeader" in spec["components"]["securitySchemes"]


# ---------------------------------------------------------------- auth
@pytest.mark.parametrize("method,path", PROTECTED)
def test_protected_routes_require_key(client, method, path):
    r = getattr(client, method)(path)
    assert_error(r, 401, "unauthorized")
    assert r.headers.get("WWW-Authenticate") == "ApiKey"


def test_ask_requires_key(client):
    assert_error(client.post("/api/v1/ask", json={"question": "hello there"}), 401, "unauthorized")


def test_upload_requires_key(client):
    r = client.post("/api/v1/documents", files={"file": ("a.txt", b"hello", "text/plain")})
    assert_error(r, 401, "unauthorized")


def test_invalid_key_rejected(client):
    assert_error(client.get("/api/v1/inventory", headers={"X-API-Key": "wrong"}), 401, "unauthorized")


def test_valid_key_accepted(client, auth):
    assert client.get("/api/v1/inventory", headers=auth).status_code == 200


def test_no_keys_configured_rejects_everything():
    c = TestClient(create_app(make_settings(api_keys=set())))
    assert_error(c.get("/api/v1/inventory", headers={"X-API-Key": TEST_KEY}), 401, "unauthorized")


# ---------------------------------------------------------------- inventory
def test_inventory_pagination(client, auth):
    r = client.get("/api/v1/inventory", params={"page": 2, "page_size": 10}, headers=auth)
    assert r.status_code == 200
    body = r.json()
    assert len(body["items"]) == 10
    p = body["pagination"]
    assert p["page"] == 2 and p["page_size"] == 10 and p["has_prev"] and p["has_next"]
    assert p["total_items"] >= 5000, "showcase inventory should have 5,000+ items"
    first = client.get("/api/v1/inventory", params={"page": 1, "page_size": 10}, headers=auth).json()
    assert {i["id"] for i in first["items"]}.isdisjoint({i["id"] for i in body["items"]})


def test_inventory_sort_price_desc(client, auth):
    body = client.get("/api/v1/inventory", params={"sort_by": "price", "sort_order": "desc", "page_size": 50},
                      headers=auth).json()
    prices = [i["price"] for i in body["items"]]
    assert prices == sorted(prices, reverse=True)


def test_inventory_filter_category_and_price(client, auth):
    cats = client.get("/api/v1/inventory/categories", headers=auth).json()
    assert cats["total_items"] >= 5000
    cat = cats["categories"][0]
    body = client.get("/api/v1/inventory",
                      params={"category": cat, "min_price": 10, "max_price": 50, "page_size": 100},
                      headers=auth).json()
    assert body["items"]
    for i in body["items"]:
        assert i["category"] == cat
        assert 10 <= i["price"] <= 50
    assert body["filters"]["category"] == cat


def test_inventory_search(client, auth):
    body = client.get("/api/v1/inventory", params={"q": "drill", "page_size": 20}, headers=auth).json()
    assert body["pagination"]["total_items"] >= 1
    for i in body["items"]:
        assert "drill" in (i["name"] + " " + (i.get("description") or "")).lower()


def test_inventory_in_stock_filter(client, auth):
    body = client.get("/api/v1/inventory", params={"in_stock": "false", "page_size": 50}, headers=auth).json()
    assert all(i["quantity"] == 0 for i in body["items"])


def test_inventory_item_lookup(client, auth):
    item = client.get("/api/v1/inventory", params={"page_size": 1}, headers=auth).json()["items"][0]
    r = client.get(f"/api/v1/inventory/{item['id']}", headers=auth)
    assert r.status_code == 200
    assert r.json()["item"]["id"] == item["id"]


def test_inventory_item_not_found(client, auth):
    assert_error(client.get("/api/v1/inventory/DOES-NOT-EXIST", headers=auth), 404, "not_found")


@pytest.mark.parametrize("params", [
    {"page": 0},
    {"page_size": 101},
    {"page_size": "abc"},
    {"sort_by": "password"},
    {"sort_order": "sideways"},
    {"min_price": -1},
    {"in_stock": "maybe"},
    {"min_price": 50, "max_price": 10},
])
def test_inventory_invalid_query_422(client, auth, params):
    r = client.get("/api/v1/inventory", params=params, headers=auth)
    assert_error(r, 422, "validation_error")


# ---------------------------------------------------------------- ask
def test_ask_returns_answer_with_sources(client, auth):
    r = client.post("/api/v1/ask", json={"question": "What is the reorder policy?", "top_k": 3}, headers=auth)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"]
    assert isinstance(body["sources"], list)
    assert body["backend"]
    assert isinstance(body["llm_generated"], bool)
    assert body["latency_ms"] >= 0


@pytest.mark.parametrize("payload", [
    {},
    {"question": ""},
    {"question": "ok"},
    {"question": "valid question", "top_k": 0},
    {"question": "valid question", "top_k": 50},
    {"question": "valid question", "filters": "Lighting"},
    {"question": 42},
])
def test_ask_invalid_body_422(client, auth, payload):
    assert_error(client.post("/api/v1/ask", json=payload, headers=auth), 422, "validation_error")


def test_ask_malformed_json_422(client, auth):
    r = client.post("/api/v1/ask", content=b"{not json", headers={**auth, "Content-Type": "application/json"})
    assert_error(r, 422, "validation_error")


# ---------------------------------------------------------------- documents
def test_document_lifecycle(client, auth):
    content = b"# Returns\n\nDamaged pallet jacks must be reported to the zorblax desk within 3 days.\n"
    r = client.post("/api/v1/documents", files={"file": ("returns_note.md", content, "text/markdown")},
                    data={"metadata": '{"team": "ops"}'}, headers=auth)
    assert r.status_code == 201, r.text
    doc = r.json()
    assert doc["filename"] == "returns_note.md"
    doc_id = doc["id"]

    listing = client.get("/api/v1/documents", headers=auth).json()
    assert any(d["id"] == doc_id for d in listing["documents"])
    assert client.get(f"/api/v1/documents/{doc_id}", headers=auth).status_code == 200

    ask = client.post("/api/v1/ask", json={"question": "zorblax desk damaged pallet jacks"}, headers=auth).json()
    assert any("zorblax" in str(s) for s in ask["sources"]) or any(
        "zorblax" in str(d) for d in ask["document_matches"]), "uploaded document should be retrievable"

    assert client.delete(f"/api/v1/documents/{doc_id}", headers=auth).json()["deleted"] is True
    assert_error(client.get(f"/api/v1/documents/{doc_id}", headers=auth), 404, "not_found")


def test_document_unsupported_type_415(client, auth):
    r = client.post("/api/v1/documents", files={"file": ("x.exe", b"MZ....", "application/octet-stream")},
                    headers=auth)
    assert_error(r, 415, "unsupported_media_type")


def test_document_empty_422(client, auth):
    r = client.post("/api/v1/documents", files={"file": ("x.txt", b"", "text/plain")}, headers=auth)
    assert_error(r, 422, "validation_error")


def test_document_bad_metadata_422(client, auth):
    r = client.post("/api/v1/documents", files={"file": ("x.txt", b"hi", "text/plain")},
                    data={"metadata": "[1,2]"}, headers=auth)
    assert_error(r, 422, "validation_error")


def test_document_missing_file_422(client, auth):
    assert_error(client.post("/api/v1/documents", headers=auth), 422, "validation_error")


def test_document_too_large_413():
    c = TestClient(create_app(make_settings(max_upload_bytes=100)))
    r = c.post("/api/v1/documents", files={"file": ("big.txt", b"a" * 101, "text/plain")},
               headers={"X-API-Key": TEST_KEY})
    assert_error(r, 413, "payload_too_large")


# ---------------------------------------------------------------- rate limiting
def test_rate_limit_per_key_429_with_retry_after():
    c = TestClient(create_app(make_settings(rate_limit_requests=3)))
    h = {"X-API-Key": TEST_KEY}
    for i in range(3):
        r = c.get("/api/v1/inventory", headers=h)
        assert r.status_code == 200
        assert r.headers["X-RateLimit-Limit"] == "3"
    r = c.get("/api/v1/inventory", headers=h)
    assert_error(r, 429, "rate_limited")
    assert int(r.headers["Retry-After"]) >= 1
    # a different key has its own bucket
    assert c.get("/api/v1/inventory", headers={"X-API-Key": OTHER_KEY}).status_code == 200


def test_rate_limit_per_ip_for_unauthenticated_routes():
    c = TestClient(create_app(make_settings(rate_limit_anon_requests=2)))
    assert c.get("/health").status_code == 200
    assert c.get("/health").status_code == 200
    r = c.get("/health")
    assert_error(r, 429, "rate_limited")
    assert "Retry-After" in r.headers


def test_failed_auth_attempts_are_ip_limited():
    c = TestClient(create_app(make_settings(rate_limit_anon_requests=2)))
    assert c.get("/api/v1/inventory").status_code == 401
    assert c.get("/api/v1/inventory", headers={"X-API-Key": "bad"}).status_code == 401
    assert_error(c.get("/api/v1/inventory"), 429, "rate_limited")


# ---------------------------------------------------------------- misc
def test_unknown_route_404_envelope(client):
    assert_error(client.get("/nope"), 404, "not_found")


def test_method_not_allowed_envelope(client):
    assert_error(client.delete("/health"), 405, "method_not_allowed")
