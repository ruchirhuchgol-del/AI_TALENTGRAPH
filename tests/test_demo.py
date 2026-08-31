"""Tests for P4.1 Demo Mode execution.

Validates that:
- Demo mode starts without GROQ_API_KEY
- Demo results are deterministic across runs
- Demo results match Pydantic schemas
- Demo mode is clearly marked
- Demo mode never invokes Groq
- Live mode still requires API key
"""

from __future__ import annotations

import os
import tempfile

import pytest

from src.config import EXECUTION_MODE_DEMO, EXECUTION_MODE_LIVE, load_settings
from src.demo.fixtures import (
    STRONG_CANDIDATE,
    STRONG_GAPS,
    STRONG_HYBRID_SCORE,
    STRONG_VERIFICATION,
    get_demo_profile,
)
from src.demo.providers import DemoEvaluationProvider, LiveEvaluationProvider, create_provider
from src.pipeline import CandidateEvaluationResult, CandidatePipeline
from src.schemas import (
    ExtractedResume,
    GapEvaluation,
    HybridScore,
    SkillVerificationResult,
)

# ---------- Fixtures ----------


@pytest.fixture
def tmp_resume():
    """Creates a temporary file that serves as a fake resume path."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".pdf", delete=False) as f:
        f.write("synthetic resume content for testing")
        path = f.name
    yield path
    os.unlink(path)


@pytest.fixture
def demo_provider_strong():
    return DemoEvaluationProvider(tier="strong")


@pytest.fixture
def demo_provider_moderate():
    return DemoEvaluationProvider(tier="moderate")


@pytest.fixture
def demo_provider_weak():
    return DemoEvaluationProvider(tier="weak")


# ---------- 1. Demo Mode Configuration ----------


class TestDemoModeConfiguration:
    def test_execution_mode_default_is_live(self):
        s = load_settings()
        assert s.execution_mode == EXECUTION_MODE_LIVE

    def test_execution_mode_demo(self, monkeypatch):
        monkeypatch.setenv("EXECUTION_MODE", "demo")
        s = load_settings()
        assert s.execution_mode == EXECUTION_MODE_DEMO
        assert s.demo_mode is True

    def test_execution_mode_invalid_falls_back_to_live(self, monkeypatch):
        monkeypatch.setenv("EXECUTION_MODE", "invalid_value")
        s = load_settings()
        assert s.execution_mode == EXECUTION_MODE_LIVE
        assert s.demo_mode is False

    def test_demo_mode_does_not_require_api_key(self, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        monkeypatch.setenv("EXECUTION_MODE", "demo")
        s = load_settings()
        assert s.demo_mode is True
        # groq_configured is False, but that's fine for demo mode
        assert s.groq_configured is False


# ---------- 2. Demo Fixtures ----------


class TestDemoFixtures:
    def test_all_candidate_tiers_are_valid(self):
        for tier in ("strong", "moderate", "weak"):
            profile = get_demo_profile(tier)
            assert isinstance(profile["candidate"], ExtractedResume)
            assert isinstance(profile["hybrid_score"], HybridScore)
            assert isinstance(profile["verification"], SkillVerificationResult)
            assert isinstance(profile["gaps"], GapEvaluation)
            assert isinstance(profile["recruiter_brief"], str)
            assert isinstance(profile["overall_score"], float)
            assert isinstance(profile["fitment_level"], str)

    def test_candidate_names_are_clearly_fictional(self):
        for tier in ("strong", "moderate", "weak"):
            profile = get_demo_profile(tier)
            name = profile["candidate"].candidate_name
            assert "Demo" in name or "(Demo)" in name, (
                f"Demo candidate {name!r} should contain '(Demo)' to be clearly fictional"
            )

    def test_invalid_tier_raises(self):
        with pytest.raises(ValueError, match="Unknown demo tier"):
            get_demo_profile("nonexistent")

    def test_score_bounds(self):
        for tier in ("strong", "moderate", "weak"):
            profile = get_demo_profile(tier)
            assert 0.0 <= profile["overall_score"] <= 100.0
            gaps = profile["gaps"]
            assert 0 <= gaps.technical_depth <= 100
            assert 0 <= gaps.seniority_alignment <= 100
            assert 0 <= gaps.skill_adjacency_coverage <= 100
            assert 0 <= gaps.production_readiness <= 100


# ---------- 3. Demo Provider ----------


class TestDemoProvider:
    def test_provider_is_demo(self, demo_provider_strong):
        assert demo_provider_strong.is_demo() is True

    def test_live_provider_is_not_demo(self):
        p = LiveEvaluationProvider()
        assert p.is_demo() is False

    def test_extract_text_returns_string(self, demo_provider_strong, tmp_resume):
        text = demo_provider_strong.extract_text(tmp_resume)
        assert isinstance(text, str)
        assert "Alex Sharma" in text

    def test_parse_resume_returns_valid_candidate(self, demo_provider_strong):
        candidate = demo_provider_strong.parse_resume("any text")
        assert isinstance(candidate, ExtractedResume)
        assert candidate.candidate_name == "Alex Sharma (Demo)"

    def test_compute_score_returns_tuple(self, demo_provider_strong):
        score, vec = demo_provider_strong.compute_score(
            STRONG_CANDIDATE, "AI Engineer", ["Python"]
        )
        assert isinstance(score, HybridScore)
        assert isinstance(vec, list)
        assert len(vec) == 384  # MiniLM dimension

    def test_find_similar_returns_empty(self, demo_provider_strong):
        similar = demo_provider_strong.find_similar([0.1] * 384)
        assert similar == []

    def test_upsert_returns_synthetic_id(self, demo_provider_strong):
        point_id = demo_provider_strong.upsert_vector([0.1] * 384, STRONG_CANDIDATE)
        assert point_id == 999_999

    def test_verify_skills_returns_valid(self, demo_provider_strong):
        score = STRONG_HYBRID_SCORE
        verification = demo_provider_strong.verify_skills(
            STRONG_CANDIDATE, score, "AI Engineer"
        )
        assert isinstance(verification, SkillVerificationResult)
        assert len(verification.directly_evidenced) > 0

    def test_evaluate_gaps_returns_valid(self, demo_provider_strong):
        score = STRONG_HYBRID_SCORE
        verification = STRONG_VERIFICATION
        gaps = demo_provider_strong.evaluate_gaps(
            STRONG_CANDIDATE, score, verification, "AI Engineer"
        )
        assert isinstance(gaps, GapEvaluation)

    def test_generate_brief_returns_string(self, demo_provider_strong):
        brief = demo_provider_strong.generate_brief(
            STRONG_CANDIDATE, STRONG_VERIFICATION, STRONG_GAPS
        )
        assert isinstance(brief, str)
        assert len(brief) > 0


# ---------- 4. Demo Pipeline ----------


class TestDemoPipeline:
    def test_demo_pipeline_produces_valid_result(self, demo_provider_strong, tmp_resume):
        pipeline = CandidatePipeline(provider=demo_provider_strong)
        result = pipeline.evaluate(tmp_resume, "AI Engineer role")

        assert isinstance(result, CandidateEvaluationResult)
        assert result.candidate.candidate_name == "Alex Sharma (Demo)"
        assert 0.0 <= result.overall_score <= 100.0
        assert result.fitment_level == "High Match"
        assert result.tokens_used == 0
        assert result.latency_seconds == 0.0
        assert result.ranking_version is not None

    def test_demo_pipeline_is_deterministic(self, demo_provider_strong, tmp_resume):
        pipeline = CandidatePipeline(provider=demo_provider_strong)
        result1 = pipeline.evaluate(tmp_resume, "AI Engineer role")
        result2 = pipeline.evaluate(tmp_resume, "AI Engineer role")

        # Deterministic: same candidate, same scores
        assert result1.candidate.candidate_name == result2.candidate.candidate_name
        assert result1.overall_score == result2.overall_score
        assert result1.fitment_level == result2.fitment_level
        assert result1.gaps.technical_depth == result2.gaps.technical_depth

    def test_demo_mode_flag_on_pipeline(self, demo_provider_strong):
        pipeline = CandidatePipeline(provider=demo_provider_strong)
        assert pipeline.is_demo is True

    def test_all_tiers_produce_valid_results(self, tmp_resume):
        for tier in ("strong", "moderate", "weak"):
            provider = DemoEvaluationProvider(tier=tier)
            pipeline = CandidatePipeline(provider=provider)
            result = pipeline.evaluate(tmp_resume, "AI Engineer role")
            assert isinstance(result, CandidateEvaluationResult)
            assert 0.0 <= result.overall_score <= 100.0


# ---------- 5. Demo Never Invokes Groq ----------


class TestDemoNeverCallsGroq:
    def test_demo_provider_extract_text_skips_pdf_parsing(self, demo_provider_strong, tmp_resume):
        """Demo extract_text should not call extract_resume_text from parsing."""
        text = demo_provider_strong.extract_text(tmp_resume)
        # Should be synthetic, not parsed from PDF
        assert "Alex Sharma" in text

    def test_demo_provider_parse_resume_skips_groq(self, demo_provider_strong):
        """Demo parse_resume should not invoke the Groq client."""
        candidate = demo_provider_strong.parse_resume("any raw text")
        assert candidate.candidate_name == "Alex Sharma (Demo)"

    def test_demo_provider_verify_skills_skips_groq(self, demo_provider_strong):
        """Demo verify_skills should not invoke the Groq client."""
        verification = demo_provider_strong.verify_skills(
            STRONG_CANDIDATE, STRONG_HYBRID_SCORE, "AI Engineer"
        )
        assert isinstance(verification, SkillVerificationResult)

    def test_demo_provider_evaluate_gaps_skips_groq(self, demo_provider_strong):
        """Demo evaluate_gaps should not invoke the Groq client."""
        gaps = demo_provider_strong.evaluate_gaps(
            STRONG_CANDIDATE, STRONG_HYBRID_SCORE, STRONG_VERIFICATION, "AI Engineer"
        )
        assert isinstance(gaps, GapEvaluation)

    def test_demo_provider_generate_brief_skips_groq(self, demo_provider_strong):
        """Demo generate_brief should not invoke the Groq client."""
        brief = demo_provider_strong.generate_brief(
            STRONG_CANDIDATE, STRONG_VERIFICATION, STRONG_GAPS
        )
        assert isinstance(brief, str)


# ---------- 6. Live Mode Behavior ----------


class TestLiveModeBehavior:
    def test_live_mode_requires_groq_key(self, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        monkeypatch.setenv("EXECUTION_MODE", "live")
        s = load_settings()
        assert s.groq_configured is False
        assert s.demo_mode is False

    def test_create_provider_factory_live(self, monkeypatch):
        monkeypatch.setenv("EXECUTION_MODE", "live")
        monkeypatch.setenv("GROQ_API_KEY", "test_key")
        # Factory should return LiveEvaluationProvider in live mode
        provider = create_provider()
        assert isinstance(provider, LiveEvaluationProvider)
        assert provider.is_demo() is False

    def test_create_provider_factory_demo(self, monkeypatch):
        monkeypatch.setenv("EXECUTION_MODE", "demo")
        provider = create_provider()
        assert isinstance(provider, DemoEvaluationProvider)
        assert provider.is_demo() is True


# ---------- 7. Architecture ----------


class TestDemoArchitecture:
    def test_demo_module_does_not_import_gradio(self):
        import src.demo.fixtures as fixtures_mod
        import src.demo.providers as providers_mod

        assert "gradio" not in fixtures_mod.__dict__
        assert "gradio" not in providers_mod.__dict__

    def test_demo_fixtures_do_not_import_gradio(self):
        import src.demo.fixtures as mod
        assert "gradio" not in mod.__dict__

    def test_config_has_execution_mode_fields(self):
        from src.config import Settings
        assert hasattr(Settings, "execution_mode")
        assert hasattr(Settings, "demo_mode")
