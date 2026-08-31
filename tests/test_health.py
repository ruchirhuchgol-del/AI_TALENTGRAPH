"""Tests for P4.2 health and readiness endpoints."""

from __future__ import annotations


class TestLiveness:
    def test_liveness_returns_true(self):
        from src.health import liveness
        assert liveness() is True

    def test_liveness_is_deterministic(self):
        from src.health import liveness
        # Should always return True regardless of state
        assert liveness() is True
        assert liveness() is True


class TestReadiness:
    def test_readiness_returns_dict_with_required_keys(self):
        from src.health import readiness
        result = readiness()
        assert isinstance(result, dict)
        assert "ready" in result
        assert "checks" in result
        assert "uptime_seconds" in result
        assert isinstance(result["ready"], bool)
        assert isinstance(result["checks"], dict)
        assert isinstance(result["uptime_seconds"], float)

    def test_readiness_config_check_passes(self):
        from src.health import readiness
        result = readiness()
        assert result["checks"].get("config") is True

    def test_readiness_uptime_positive(self):
        from src.health import readiness
        result = readiness()
        assert result["uptime_seconds"] >= 0.0

    def test_readiness_does_not_expose_secrets(self):
        from src.health import readiness
        result = readiness()
        import json
        serialized = json.dumps(result)
        # Should never contain API key material
        assert "sk-" not in serialized
        assert "groq_api_key" not in serialized.lower()

    def test_readiness_groq_status_is_informational(self):
        """groq_configured is informational — demo mode is still 'ready'
        even when Groq is not configured."""
        from src.health import readiness
        result = readiness()
        # groq_configured may be True or False, but should be present
        assert "groq_configured" in result["checks"]


class TestHealthArchitecture:
    def test_health_module_does_not_import_gradio(self):
        import src.health as mod
        assert "gradio" not in mod.__dict__
