"""Tests for P6.1 API Authentication — Bearer token / X-API-Key."""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def auth_client():
    """Client with auth enabled."""
    os.environ["API_AUTH_SECRET"] = "test-secret-key-12345"
    # Reset the auth module's cached secret
    import src.api.auth as auth_mod
    auth_mod._api_secret = "test-secret-key-12345"
    auth_mod._secret_loaded = True
    try:
        from src.api.app import app
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        auth_mod._api_secret = None
        auth_mod._secret_loaded = False
        os.environ.pop("API_AUTH_SECRET", None)


@pytest.fixture
def no_auth_client():
    """Client with auth disabled (no secret configured)."""
    os.environ.pop("API_AUTH_SECRET", None)
    import src.api.auth as auth_mod
    auth_mod._api_secret = None
    auth_mod._secret_loaded = False
    try:
        from src.api.app import app
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        pass


class TestPublicEndpoints:
    def test_health_always_public(self, auth_client):
        resp = auth_client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["alive"] is True

    def test_ready_always_public(self, auth_client):
        resp = auth_client.get("/ready")
        assert resp.status_code in (200, 503)


class TestMissingApiKey:
    def test_missing_key_rejected(self, auth_client):
        resp = auth_client.get("/metrics")
        assert resp.status_code == 401

    def test_missing_key_rejected_for_evaluations(self, auth_client):
        resp = auth_client.get("/evaluations/some-id")
        assert resp.status_code == 401

    def test_missing_key_rejected_for_history(self, auth_client):
        resp = auth_client.get("/candidates/some-id/history")
        assert resp.status_code == 401


class TestInvalidApiKey:
    def test_invalid_key_rejected(self, auth_client):
        resp = auth_client.get("/metrics", headers={"X-API-Key": "wrong-key"})
        assert resp.status_code == 401

    def test_invalid_bearer_token_rejected(self, auth_client):
        resp = auth_client.get("/metrics", headers={"Authorization": "Bearer wrong-token"})
        assert resp.status_code == 401


class TestValidApiKey:
    def test_valid_x_api_key_accepted(self, auth_client):
        resp = auth_client.get("/metrics", headers={"X-API-Key": "test-secret-key-12345"})
        assert resp.status_code == 200

    def test_valid_bearer_token_accepted(self, auth_client):
        resp = auth_client.get(
            "/metrics",
            headers={"Authorization": "Bearer test-secret-key-12345"},
        )
        assert resp.status_code == 200


class TestNoAuthMode:
    def test_no_auth_allows_all(self, no_auth_client):
        resp = no_auth_client.get("/metrics")
        assert resp.status_code == 200

    def test_no_auth_allows_evaluations(self, no_auth_client):
        resp = no_auth_client.get("/evaluations/some-id")
        # Should not be 401 (may be 404/503 but not auth failure)
        assert resp.status_code != 401


class TestSecretNotInResponse:
    def test_401_does_not_leak_secret(self, auth_client):
        resp = auth_client.get("/metrics")
        body = resp.text
        assert "test-secret-key-12345" not in body
        assert "API_AUTH_SECRET" not in body


class TestAuthArchitecture:
    def test_auth_module_does_not_import_gradio(self):
        import src.api.auth as mod
        assert "gradio" not in mod.__dict__

    def test_auth_module_uses_constant_time_compare(self):
        import src.api.auth as mod
        assert hasattr(mod, "_constant_time_compare")
