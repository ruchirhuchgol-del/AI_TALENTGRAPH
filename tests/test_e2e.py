"""End-to-end evaluation tests (FINAL-P2).

Tests the complete pipeline flow for both demo and live modes,
proving that every stage actually executes and produces valid output.
"""

from __future__ import annotations

import os
import tempfile
from unittest.mock import MagicMock

import pytest

from src.pipeline import CandidateEvaluationResult, CandidatePipeline
from src.ranking import RANKING_VERSION
from src.schemas import (
    AgentOutputError,
    GroqNotConfiguredError,
    ParsingError,
)


def _make_resume_file(content: str = "test resume content") -> str:
    """Creates a temporary resume file and returns its path."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".pdf", delete=False) as f:
        f.write(content)
        return f.name


class TestDemoEndToEnd:
    """Complete demo mode pipeline: every stage executes deterministically."""

    def test_demo_full_pipeline_strong(self):
        """Strong candidate: full pipeline produces valid result."""
        from src.demo.providers import DemoEvaluationProvider

        path = _make_resume_file()
        try:
            pipeline = CandidatePipeline(provider=DemoEvaluationProvider("strong"))
            result = pipeline.evaluate(path, "AI Engineer role")

            assert isinstance(result, CandidateEvaluationResult)
            assert result.candidate.candidate_name == "Alex Sharma (Demo)"
            assert 0.0 <= result.overall_score <= 100.0
            assert result.fitment_level in ("Strong Match", "High Match", "Moderate Match", "Weak Match")
            assert result.tokens_used == 0  # no Groq calls in demo
            assert result.latency_seconds == 0.0
            assert result.ranking_version == RANKING_VERSION
            assert result.source_file.endswith(".pdf")
            assert result.telemetry is not None
            assert result.telemetry.status == "completed"
            assert result.telemetry.execution_mode == "demo"
        finally:
            os.unlink(path)

    def test_demo_full_pipeline_moderate(self):
        """Moderate candidate: full pipeline produces valid result."""
        from src.demo.providers import DemoEvaluationProvider

        path = _make_resume_file()
        try:
            pipeline = CandidatePipeline(provider=DemoEvaluationProvider("moderate"))
            result = pipeline.evaluate(path, "AI Engineer role")

            assert isinstance(result, CandidateEvaluationResult)
            assert result.candidate.candidate_name == "Jordan Rivera (Demo)"
            assert 0.0 <= result.overall_score <= 100.0
            assert result.telemetry.status == "completed"
        finally:
            os.unlink(path)

    def test_demo_full_pipeline_weak(self):
        """Weak candidate: full pipeline produces valid result."""
        from src.demo.providers import DemoEvaluationProvider

        path = _make_resume_file()
        try:
            pipeline = CandidatePipeline(provider=DemoEvaluationProvider("weak"))
            result = pipeline.evaluate(path, "AI Engineer role")

            assert isinstance(result, CandidateEvaluationResult)
            assert result.candidate.candidate_name == "Casey Morgan (Demo)"
            assert 0.0 <= result.overall_score <= 100.0
            assert result.telemetry.status == "completed"
        finally:
            os.unlink(path)

    def test_demo_deterministic_across_runs(self):
        """Same input produces same output every time."""
        from src.demo.providers import DemoEvaluationProvider

        path = _make_resume_file()
        try:
            pipeline = CandidatePipeline(provider=DemoEvaluationProvider("strong"))
            r1 = pipeline.evaluate(path, "AI Engineer role")
            r2 = pipeline.evaluate(path, "AI Engineer role")

            assert r1.candidate.candidate_name == r2.candidate.candidate_name
            assert r1.overall_score == r2.overall_score
            assert r1.fitment_level == r2.fitment_level
            assert r1.gaps.technical_depth == r2.gaps.technical_depth
            assert r1.gaps.seniority_alignment == r2.gaps.seniority_alignment
            assert r1.verification.directly_evidenced == r2.verification.directly_evidenced
        finally:
            os.unlink(path)

    def test_demo_all_stages_present_in_telemetry(self):
        """Every pipeline stage is timed in telemetry."""
        from src.demo.providers import DemoEvaluationProvider

        path = _make_resume_file()
        try:
            pipeline = CandidatePipeline(provider=DemoEvaluationProvider("strong"))
            result = pipeline.evaluate(path, "AI Engineer role")

            stages = {s.stage for s in result.telemetry.stage_timings}
            expected_stages = {
                "resume_extraction", "resume_parsing", "target_skill_extraction",
                "hybrid_scoring", "qdrant_upsert",
                "agent_2_verification", "agent_3_gap_evaluation",
                "agent_4_recruiter_brief", "ranking",
            }
            assert expected_stages.issubset(stages)
            for st in result.telemetry.stage_timings:
                assert st.elapsed_seconds >= 0
        finally:
            os.unlink(path)

    def test_demo_no_groq_api_call(self):
        """Demo mode must not make any Groq API call."""
        from unittest.mock import patch

        from src.demo.providers import DemoEvaluationProvider

        path = _make_resume_file()
        try:
            pipeline = CandidatePipeline(provider=DemoEvaluationProvider("strong"))
            with patch("src.demo.providers.LiveEvaluationProvider") as MockLive:
                result = pipeline.evaluate(path, "AI Engineer role")
                assert result.candidate.candidate_name == "Alex Sharma (Demo)"
                MockLive.assert_not_called()
        finally:
            os.unlink(path)

    def test_demo_persistence_if_enabled(self):
        """Demo evaluations persist to DB when store is provided."""
        from src.demo.providers import DemoEvaluationProvider
        from src.persistence.database import get_session_factory, init_db
        from src.persistence.repositories import EvaluationStore

        init_db()
        factory = get_session_factory()
        session = factory()
        try:
            store = EvaluationStore(session)
            pipeline = CandidatePipeline(
                provider=DemoEvaluationProvider("strong"),
                evaluation_store=store,
            )
            path = _make_resume_file()
            try:
                result = pipeline.evaluate(path, "AI Engineer role")
                assert result.telemetry.evaluation_id is not None
                session.commit()
                from src.persistence.models import Evaluation
                eval_record = session.get(Evaluation, result.telemetry.evaluation_id)
                assert eval_record is not None
                assert eval_record.status.value == "COMPLETED"
                assert eval_record.overall_score is not None
            finally:
                os.unlink(path)
        finally:
            session.close()


class TestErrorPropagation:
    """Verify typed errors propagate without fabrication."""

    def test_parsing_error_propagates(self):
        """ParsingError must propagate without fabrication."""

        class _ParsingFailProvider:
            def is_demo(self):
                return False
            def extract_text(self, _path):
                raise ParsingError("PDF corrupt")
            def parse_resume(self, _text):
                return MagicMock()
            def compute_score(self, _c, _jd, _ts):
                return MagicMock(), []
            def find_similar(self, _vec, limit=5):
                return []
            def upsert_vector(self, _vec, _c):
                return 1
            def verify_skills(self, _c, _s, _jd):
                return MagicMock()
            def evaluate_gaps(self, _c, _s, _v, _jd):
                return MagicMock()
            def generate_brief(self, _c, _v, _g):
                return "brief"

        path = _make_resume_file()
        try:
            pipeline = CandidatePipeline(provider=_ParsingFailProvider())
            with pytest.raises(ParsingError, match="PDF corrupt"):
                pipeline.evaluate(path, "AI Engineer")
        finally:
            os.unlink(path)

    def test_groq_not_configured_error_propagates(self):
        """GroqNotConfiguredError must propagate without fabrication."""

        class _NoGroqProvider:
            def is_demo(self):
                return False
            def extract_text(self, _path):
                return "text"
            def parse_resume(self, _text):
                raise GroqNotConfiguredError("No API key")
            def compute_score(self, _c, _jd, _ts):
                return MagicMock(), []
            def find_similar(self, _vec, limit=5):
                return []
            def upsert_vector(self, _vec, _c):
                return 1
            def verify_skills(self, _c, _s, _jd):
                return MagicMock()
            def evaluate_gaps(self, _c, _s, _v, _jd):
                return MagicMock()
            def generate_brief(self, _c, _v, _g):
                return "brief"

        path = _make_resume_file()
        try:
            pipeline = CandidatePipeline(provider=_NoGroqProvider())
            with pytest.raises(GroqNotConfiguredError, match="No API key"):
                pipeline.evaluate(path, "AI Engineer")
        finally:
            os.unlink(path)

    def test_agent_output_error_propagates(self):
        """AgentOutputError must propagate without fabrication."""

        class _AgentFailProvider:
            def is_demo(self):
                return False
            def extract_text(self, _path):
                return "text"
            def parse_resume(self, _text):
                from src.schemas import ExtractedResume
                return ExtractedResume(
                    candidate_name="Test", skills=["Python"],
                    years_experience=3.0, education="BS CS",
                )
            def compute_score(self, _c, _jd, _ts):
                from src.schemas import HybridScore
                return HybridScore(cosine_similarity=0.5, graph_adjacency_score=0.5,
                                   hybrid_score=0.5, inferred_matches=[]), [0.1] * 384
            def find_similar(self, _vec, limit=5):
                return []
            def upsert_vector(self, _vec, _c):
                return 1
            def verify_skills(self, _c, _s, _jd):
                raise AgentOutputError("Malformed agent output")
            def evaluate_gaps(self, _c, _s, _v, _jd):
                return MagicMock()
            def generate_brief(self, _c, _v, _g):
                return "brief"

        path = _make_resume_file()
        try:
            pipeline = CandidatePipeline(provider=_AgentFailProvider())
            with pytest.raises(AgentOutputError, match="Malformed agent output"):
                pipeline.evaluate(path, "AI Engineer")
        finally:
            os.unlink(path)

    def test_failure_persists_when_store_enabled(self):
        """Agent failure after begin_evaluation persists with FAILED status."""
        from src.persistence.database import get_session_factory, init_db
        from src.persistence.models import Evaluation, EvaluationStatus
        from src.persistence.repositories import EvaluationStore
        from src.schemas import ExtractedResume, HybridScore

        class _AgentFailProvider:
            """Fails during verify_skills (Agent 2), AFTER begin_evaluation."""
            def is_demo(self):
                return False
            def extract_text(self, _path):
                return "resume text"
            def parse_resume(self, _text):
                return ExtractedResume(
                    candidate_name="Test Candidate", skills=["Python"],
                    years_experience=3.0, education="BS CS",
                )
            def compute_score(self, _c, _jd, _ts):
                return HybridScore(
                    cosine_similarity=0.5, graph_adjacency_score=0.5,
                    hybrid_score=0.5, inferred_matches=[],
                ), [0.1] * 384
            def find_similar(self, _vec, limit=5):
                return []
            def upsert_vector(self, _vec, _c):
                return 1
            def verify_skills(self, _c, _s, _jd):
                raise AgentOutputError("Agent 2 failed")
            def evaluate_gaps(self, _c, _s, _v, _jd):
                return MagicMock()
            def generate_brief(self, _c, _v, _g):
                return "brief"

        init_db()
        factory = get_session_factory()
        session = factory()
        try:
            store = EvaluationStore(session)
            pipeline = CandidatePipeline(
                provider=_AgentFailProvider(),
                evaluation_store=store,
            )
            path = _make_resume_file()
            try:
                with pytest.raises(AgentOutputError):
                    pipeline.evaluate(path, "AI Engineer")
                session.commit()
                from sqlalchemy import select
                failed = session.execute(
                    select(Evaluation).where(Evaluation.status == EvaluationStatus.FAILED)
                ).scalars().all()
                assert len(failed) > 0, "Expected a FAILED evaluation record"
                assert failed[0].failed_stage is not None
                assert failed[0].error_type == "AgentOutputError"
            finally:
                os.unlink(path)
        finally:
            session.close()
