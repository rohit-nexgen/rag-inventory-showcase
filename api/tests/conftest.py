from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

API_DIR = Path(__file__).resolve().parents[1]
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from inventory_api.config import Settings  # noqa: E402
from inventory_api.main import create_app  # noqa: E402

TEST_KEY = "test-key-0123456789"
OTHER_KEY = "test-key-abcdefghij"


def make_settings(**overrides) -> Settings:
    base = dict(api_keys={TEST_KEY, OTHER_KEY}, rate_limit_requests=1000, rate_limit_anon_requests=1000)
    base.update(overrides)
    return Settings(**base)


@pytest.fixture(scope="session")
def app():
    return create_app(make_settings())


@pytest.fixture()
def client(app):
    app.state.limiter.reset()
    return TestClient(app)


@pytest.fixture()
def auth():
    return {"X-API-Key": TEST_KEY}
