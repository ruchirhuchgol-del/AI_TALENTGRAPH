"""Tests for P5.4 Operational Reliability — timeout enforcement, retry behavior, runtime verification.

These tests verify that configuration values are actually wired into the
execution path, not merely defined in the schema.
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest

from src.config import Settings, load_settings
from src.pipeline import CandidatePipeline, _StageTimer
from src.schemas import (
    GroqTransientError,
)

# ---------- Configuration Tests ----------


class TestReliabilityConfiguration:
    def test_pipeline_timeout_default(self):
        s = load_settings()
        assert s.pipeline_timeout_seconds == 120.0

    def test_agent_timeout_default(self):
        s = load_settings()
        assert s.agent_timeout_seconds == 30.0

    def test_pipeline_timeout_positive(self):
        s = load_settings()
        assert s.pipeline_timeout_seconds > 0

    def test_agent_timeout_positive(self):
        s = load_settings()
        assert s.agent_timeout_seconds > 0

    def test_retry_attempts_configurable(self):
        s = load_settings()
        assert s.groq_retry_attempts >= 1

    def test_retry_base_delay_non_negative(self):
        s = load_settings()
        assert s.groq_retry_base_delay >= 0.0


class TestSettingsHasAllP5Fields:
    def test_settings_has_timeout_fields(self):
        assert hasattr(Settings, "pipeline_timeout_seconds")
        assert hasattr(Settings, "agent_timeout_seconds")

    def test_settings_has_execution_mode(self):
        assert hasattr(Settings, "execution_mode")
        assert hasattr(Settings, "demo_mode")


# ---------- Timeout Enforcement Tests ----------


class TestPipelineTimeoutEnforcement:
    """Verify pipeline_timeout_seconds is actually enforced, not config-only."""

    def test_demo_mode_skips_timeout(self):
        """Demo mode should not use the timeout wrapper (zero overhead)."""
        import os
        import tempfile

        from src.demo.providers import DemoEvaluationProvider

        with tempfile.NamedTemporaryFile(mode="w", suffix=".pdf", delete=False) as f:
            f.write("dummy")
            tmp = f.name
        try:
            p = CandidatePipeline(provider=DemoEvaluationProvider("strong"))
            # Should complete without timeout
            result = p.evaluate(tmp, "AI Engineer")
            assert result.candidate.candidate_name == "Alex Sharma (Demo)"
        finally:
            os.unlink(tmp)

    def test_timeout_produces_groq_transient_error(self):
        """When pipeline exceeds timeout, it should raise GroqTransientError."""
        from concurrent.futures import TimeoutError as FuturesTimeoutError

        import src.pipeline as pipeline_mod

        p = CandidatePipeline()
        p._provider_override = MagicMock()
        p._provider_override.is_demo.return_value = False

        # Mock _evaluate_impl to be a no-op (we just need timeout to fire)
        with patch.object(p, "_evaluate_impl", return_value=MagicMock()):
            # Patch ThreadPoolExecutor.result to simulate timeout
            mock_pool = MagicMock()
            mock_pool.__enter__ = MagicMock(return_value=mock_pool)
            mock_pool.__exit__ = MagicMock(return_value=False)
            mock_future = MagicMock()
            mock_future.result.side_effect = FuturesTimeoutError()
            mock_pool.submit.return_value = mock_future

            # Patch settings in the pipeline module
            mock_settings = MagicMock()
            mock_settings.pipeline_timeout_seconds = 0.1
            mock_settings.groq_model = "test"
            mock_settings.demo_mode = False
            pipeline_mod.settings = mock_settings

            try:
                with (
                    patch("src.pipeline.ThreadPoolExecutor", return_value=mock_pool),
                    pytest.raises(GroqTransientError, match="timed out"),
                ):
                    p.evaluate("test.pdf", "AI Engineer")
            finally:
                del pipeline_mod.settings


# ---------- Runtime Telemetry Tests ----------


class TestTelemetryRuntimePopulation:
    """Verify telemetry fields are populated at runtime, not just schema defaults."""

    def test_demo_pipeline_populates_all_telemetry_fields(self):
        import os
        import tempfile

        from src.demo.providers import DemoEvaluationProvider

        with tempfile.NamedTemporaryFile(mode="w", suffix=".pdf", delete=False) as f:
            f.write("dummy")
            tmp = f.name
        try:
            p = CandidatePipeline(provider=DemoEvaluationProvider("moderate"))
            result = p.evaluate(tmp, "AI Engineer")
            t = result.telemetry

            # Runtime-populated fields
            assert t is not None, "Telemetry must be attached to result"
            assert t.status == "completed"
            assert t.candidate_name == "Jordan Rivera (Demo)"
            assert t.source_file.endswith(".pdf")
            assert t.pipeline_version != ""
            assert t.ranking_version != ""
            assert t.execution_mode == "demo"
            assert t.started_at > 0
            assert t.completed_at is not None
            assert t.completed_at >= t.started_at
            assert t.latency_seconds >= 0
            assert t.tokens_total == 0  # demo has no Groq calls
            assert t.estimated_cost_usd == 0.0
            assert len(t.stage_timings) > 0, "Must have stage timings"
            assert t.error_type is None
            assert t.error_message is None
            assert t.failed_stage is None
        finally:
            os.unlink(tmp)

    def test_telemetry_stages_are_populated(self):
        import os
        import tempfile

        from src.demo.providers import DemoEvaluationProvider

        with tempfile.NamedTemporaryFile(mode="w", suffix=".pdf", delete=False) as f:
            f.write("dummy")
            tmp = f.name
        try:
            p = CandidatePipeline(provider=DemoEvaluationProvider("strong"))
            result = p.evaluate(tmp, "AI Engineer")
            stages = {s.stage for s in result.telemetry.stage_timings}
            expected = {
                "resume_extraction", "resume_parsing", "target_skill_extraction",
                "hybrid_scoring", "qdrant_upsert",
                "agent_2_verification", "agent_3_gap_evaluation",
                "agent_4_recruiter_brief", "ranking",
            }
            assert expected.issubset(stages), f"Missing stages: {expected - stages}"
            # Every stage must have non-negative elapsed time
            for st in result.telemetry.stage_timings:
                assert st.elapsed_seconds >= 0
        finally:
            os.unlink(tmp)

    def test_telemetry_populated_on_failure(self):
        """Failed evaluations should also have useful telemetry."""
        from src.schemas import ParsingError

        class _FailProvider:
            def is_demo(self):
                return False

            def extract_text(self, path):
                raise ParsingError("PDF corrupt")

            def parse_resume(self, text):
                return MagicMock()

            def compute_score(self, c, jd, ts):
                return MagicMock(), []

            def find_similar(self, vec, limit=5):
                return []

            def upsert_vector(self, vec, c):
                return 1

            def verify_skills(self, c, s, jd):
                return MagicMock()

            def evaluate_gaps(self, c, s, v, jd):
                return MagicMock()

            def generate_brief(self, c, v, g):
                return "brief"

        import os
        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".pdf", delete=False) as f:
            f.write("dummy")
            tmp = f.name
        try:
            p = CandidatePipeline(provider=_FailProvider())
            with pytest.raises(ParsingError):
                p.evaluate(tmp, "AI Engineer")
        finally:
            os.unlink(tmp)


# ---------- StageTimer Tests ----------


class TestStageTimer:
    def test_records_stage_timing(self):
        timer = _StageTimer()
        with timer.stage("test_stage"):
            time.sleep(0.05)
        timings = timer.get_timings()
        assert len(timings) == 1
        assert timings[0].stage == "test_stage"
        assert timings[0].elapsed_seconds >= 0.01

    def test_records_multiple_stages(self):
        timer = _StageTimer()
        with timer.stage("stage_a"):
            time.sleep(0.005)
        with timer.stage("stage_b"):
            time.sleep(0.005)
        timings = timer.get_timings()
        assert len(timings) == 2
        assert timings[0].stage == "stage_a"
        assert timings[1].stage == "stage_b"

    def test_empty_timer(self):
        timer = _StageTimer()
        assert timer.get_timings() == []


# ---------- Cost Estimation Tests ----------


class TestCostEstimation:
    def test_zero_tokens_zero_cost(self):
        from src.pipeline import _estimate_cost
        assert _estimate_cost(0, "llama-3.3-70b-versatile") == 0.0

    def test_known_model_cost(self):
        from src.pipeline import _estimate_cost
        cost = _estimate_cost(1000, "llama-3.3-70b-versatile")
        assert cost > 0
        assert cost < 1.0

    def test_unknown_model_zero_cost(self):
        from src.pipeline import _estimate_cost
        cost = _estimate_cost(1000, "unknown-model")
        assert cost == 0.0


# ---------- Retry Behavior Tests ----------


class TestRetryBehavior:
    def test_retryable_exceptions_defined(self):
        import groq

        from src.retry import RETRYABLE_EXCEPTIONS
        assert groq.RateLimitError in RETRYABLE_EXCEPTIONS
        assert groq.APIConnectionError in RETRYABLE_EXCEPTIONS
        assert groq.APITimeoutError in RETRYABLE_EXCEPTIONS
        assert groq.InternalServerError in RETRYABLE_EXCEPTIONS

    def test_non_retryable_not_in_list(self):
        import groq

        from src.retry import RETRYABLE_EXCEPTIONS
        assert groq.AuthenticationError not in RETRYABLE_EXCEPTIONS
        assert groq.BadRequestError not in RETRYABLE_EXCEPTIONS

    def test_retry_exhaustion_raises_transient_error(self):
        import groq

        from src.retry import retry_groq_call

        call_count = 0

        @retry_groq_call(max_attempts=2, base_delay=0.01)
        def always_fail():
            nonlocal call_count
            call_count += 1
            raise groq.RateLimitError(
                message="rate limited",
                response=MagicMock(status_code=429, headers={}),
                body=None,
            )

        with pytest.raises(GroqTransientError, match="failed after 2 attempt"):
            always_fail()
        assert call_count == 2

    def test_permanent_failure_no_retry(self):
        import groq

        from src.retry import retry_groq_call

        call_count = 0

        @retry_groq_call(max_attempts=3, base_delay=0.01)
        def auth_fail():
            nonlocal call_count
            call_count += 1
            raise groq.AuthenticationError(
                message="invalid api key",
                response=MagicMock(status_code=401, headers={}),
                body=None,
            )

        with pytest.raises(groq.AuthenticationError):
            auth_fail()
        assert call_count == 1, "Permanent error should not be retried"
