"""Only requests with an API key get in."""
import pytest
from fastapi.testclient import TestClient

import auth
import main


@pytest.mark.parametrize("headers, status", [
    ({}, 401),
    ({"Authorization": "Bearer wrong"}, 401),
    ({"Authorization": "Bearer test-key"}, 200),
    ({"Authorization": "Bearer second-key"}, 200),
    ({"x-api-key": "test-key"}, 200),
])
@pytest.mark.parametrize("path", ["/v1/models", "/api/tags"])
def test_key_required(path, headers, status):
    assert TestClient(main.app).get(path, headers=headers).status_code == status


def test_health_needs_no_key():
    assert TestClient(main.app).get("/health").status_code == 200


def test_without_configured_keys_nobody_gets_in(monkeypatch, gateway):
    monkeypatch.setattr(auth, "API_KEYS", [])
    assert gateway.get("/v1/models").status_code == 503
