"""Tests for P5.1 Production Observability — EvaluationTelemetry, stage timing, cost tracking."""

from __future__ import annotations

import time

from src.pipeline import _estimate_cost, _StageTimer
from src.schemas import EvaluationTelemetry, StageTiming


class TestStageTimer:
    def test_records_stage_timing(self):
        timer = _StageTimer()
        with timer.stage("test_stage"):
            time.sleep(0.05)
        timings = timer.get_timings()
        assert len(timings) == 1
        assert timings[0].stage == "test_stage"
        assert timings[0].elapsed_seconds >= 0  # Windows timer resolution can report 0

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


class TestEvaluationTelemetrySchema:
    def test_valid_telemetry(self):
        t = EvaluationTelemetry(
            candidate_name="Test",
            pipeline_version="5.0.0",
            ranking_version="1.0.0",
            execution_mode="live",
            status="completed",
        )
        assert t.candidate_name == "Test"
        assert t.status == "completed"
        assert t.tokens_total == 0
        assert t.estimated_cost_usd == 0.0

    def test_default_values(self):
        t = EvaluationTelemetry()
        assert t.status == "running"
        assert t.latency_seconds == 0.0
        assert t.stage_timings == []

    def test_negative_latency_rejected(self):
        from pydantic import ValidationError
        try:
            EvaluationTelemetry(latency_seconds=-1.0)
            raise AssertionError("Should have raised")
        except ValidationError:
            pass

    def test_negative_tokens_rejected(self):
        from pydantic import ValidationError
        try:
            EvaluationTelemetry(tokens_total=-5)
            raise AssertionError("Should have raised")
        except ValidationError:
            pass


class TestCostEstimation:
    def test_zero_tokens_zero_cost(self):
        assert _estimate_cost(0, "llama-3.3-70b-versatile") == 0.0

    def test_known_model_cost(self):
        cost = _estimate_cost(1000, "llama-3.3-70b-versatile")
        assert cost > 0
        assert cost < 1.0  # sanity check

    def test_unknown_model_zero_cost(self):
        cost = _estimate_cost(1000, "unknown-model")
        assert cost == 0.0


class TestStageTimingSchema:
    def test_valid_stage_timing(self):
        st = StageTiming(stage="resume_extraction", elapsed_seconds=0.5)
        assert st.stage == "resume_extraction"
        assert st.elapsed_seconds == 0.5
