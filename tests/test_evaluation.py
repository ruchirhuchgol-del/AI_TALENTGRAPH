"""Tests for P5.2 Evaluation Governance — EvaluationRun model."""

from __future__ import annotations

from pydantic import ValidationError

from src.schemas import EvaluationRun


class TestEvaluationRunSchema:
    def test_valid_run(self):
        run = EvaluationRun(
            run_id="run-001",
            dataset_version="1.0",
            ranking_version="1.0.0",
            pipeline_version="5.0.0",
            execution_mode="live",
            model_version="llama-3.3-70b-versatile",
            ndcg_at_1=1.000,
            ndcg_at_3=0.966,
            precision_at_1=1.00,
            precision_at_3=1.00,
            spearman=0.789,
            total_candidates=24,
            total_jds=11,
        )
        assert run.run_id == "run-001"
        assert run.spearman == 0.789
        assert run.total_candidates == 24

    def test_minimal_run(self):
        run = EvaluationRun(run_id="run-minimal")
        assert run.run_id == "run-minimal"
        assert run.status == "running"
        assert run.spearman is None
        assert run.total_candidates == 0

    def test_missing_run_id_rejected(self):
        try:
            EvaluationRun()
            raise AssertionError("Should require run_id")
        except ValidationError:
            pass

    def test_run_id_must_be_string(self):
        run = EvaluationRun(run_id="abc-123")
        assert run.run_id == "abc-123"
