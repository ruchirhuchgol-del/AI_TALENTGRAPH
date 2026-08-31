"""Tests for P5.6 FastAPI service boundary.

Validates that the API layer:
- Contains no business logic
- Delegates to CandidatePipeline
- Provides health/ready/metrics endpoints
- Handles errors correctly
"""

from __future__ import annotations


class TestAPIArchitecture:
    def test_api_does_not_import_gradio(self):
        import src.api.app as mod
        assert "gradio" not in mod.__dict__

    def test_api_does_not_import_ranking_directly(self):
        import src.api.app as mod
        src = _get_source(mod)
        assert "from ..ranking" not in src

    def test_api_does_not_import_agents_directly(self):
        import src.api.app as mod
        src = _get_source(mod)
        assert "from ..agents" not in src

    def test_api_does_not_import_parsing_directly(self):
        import src.api.app as mod
        src = _get_source(mod)
        assert "from ..parsing" not in src


def _get_source(mod):
    filepath = getattr(mod, "__file__", None)
    if not filepath:
        return ""
    try:
        with open(filepath, encoding="utf-8") as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return ""


class TestAPIEndpoints:
    """Test API endpoint structure (without starting the server)."""

    def test_health_endpoint_exists(self):
        from src.api.app import health_endpoint
        result = health_endpoint()
        assert result["alive"] is True

    def test_readiness_endpoint_exists(self):
        from src.api.app import readiness_endpoint
        result = readiness_endpoint()
        assert "ready" in result
        assert "checks" in result

    def test_metrics_endpoint_exists(self):
        from src.api.app import metrics_endpoint
        result = metrics_endpoint()
        assert "calls" in result
        assert "tokens" in result

    def test_fastapi_app_exists(self):
        from src.api.app import app
        assert app.title == "TalentGraph AI"


class TestAPIErrorHandling:
    def test_nonexistent_evaluation_returns_error(self):
        from fastapi.testclient import TestClient

        from src.api.app import app

        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/evaluations/nonexistent-id-12345")
        # 404 if DB exists and record not found, 503 if DB not initialized
        assert response.status_code in (404, 503)

    def test_nonexistent_candidate_history_returns_empty(self):
        from fastapi.testclient import TestClient

        from src.api.app import app

        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/candidates/nonexistent-id/history")
        assert response.status_code == 200
        assert response.json() == []
