"""Unit and integration tests for CandidatePipeline application service (P2).

Validates CandidateEvaluationResult schema contracts, orchestration sequence,
typed error propagation, single/batch execution, deterministic ranking delegation,
and architectural boundaries (no UI/Gradio dependencies).
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from pydantic import ValidationError

from src.pipeline import CandidateEvaluationResult, CandidatePipeline
from src.ranking import RankingEngine
from src.schemas import (
    AgentOutputError,
    ExtractedResume,
    GapEvaluation,
    GroqNotConfiguredError,
    GroqTransientError,
    HybridScore,
    InferredSkill,
    ParsingError,
    SimilarCandidate,
    SkillVerificationResult,
)

# ---------------------------------------------------------------------------
# Mock provider for testing pipeline orchestration
# ---------------------------------------------------------------------------


class _MockProvider:
    """A test double that implements the EvaluationProvider interface
    and records call order for orchestration assertions."""

    def __init__(
        self,
        candidate=None,
        hybrid_score=None,
        verification=None,
        gaps=None,
        recruiter_brief="brief",
        similar=None,
        call_order=None,
    ):
        self._candidate = candidate
        self._hybrid_score = hybrid_score
        self._verification = verification
        self._gaps = gaps
        self._recruiter_brief = recruiter_brief
        self._similar = similar or []
        self._call_order = call_order if call_order is not None else []
        # Configurable error injection: maps method name → exception to raise
        self._errors: dict[str, Exception] = {}

    def inject_error(self, method_name: str, exc: Exception):
        self._errors[method_name] = exc

    def _check_error(self, method_name: str):
        if method_name in self._errors:
            raise self._errors[method_name]

    def extract_text(self, resume_path: str) -> str:
        self._call_order.append("extract_text")
        self._check_error("extract_text")
        return "synthetic resume text"

    def parse_resume(self, raw_text: str):
        self._call_order.append("parse_resume")
        self._check_error("parse_resume")
        return self._candidate

    def compute_score(self, candidate, job_description, target_skills):
        self._call_order.append("compute_score")
        self._check_error("compute_score")
        return self._hybrid_score, np.zeros(384)

    def find_similar(self, candidate_vector, limit=5):
        self._call_order.append("find_similar")
        self._check_error("find_similar")
        return self._similar

    def upsert_vector(self, vector, candidate):
        self._call_order.append("upsert_vector")
        self._check_error("upsert_vector")
        return 1

    def verify_skills(self, candidate, score, job_description):
        self._call_order.append("verify_skills")
        self._check_error("verify_skills")
        return self._verification

    def evaluate_gaps(self, candidate, score, verification, job_description):
        self._call_order.append("evaluate_gaps")
        self._check_error("evaluate_gaps")
        return self._gaps

    def generate_brief(self, candidate, verification, gaps):
        self._call_order.append("generate_brief")
        self._check_error("generate_brief")
        return self._recruiter_brief

    def is_demo(self) -> bool:
        return False


@pytest.fixture
def sample_candidate() -> ExtractedResume:
    return ExtractedResume(
        candidate_name="Jordan Ellis",
        skills=["Python", "crewAI", "FastAPI", "Docker"],
        years_experience=4.0,
        education="B.Tech CS",
        verifiable_metrics=["Cut latency 30%"],
    )


@pytest.fixture
def sample_hybrid_score() -> HybridScore:
    return HybridScore(
        cosine_similarity=0.85,
        graph_adjacency_score=0.75,
        hybrid_score=0.78,
        inferred_matches=["crewAI -> LangChain"],
    )


@pytest.fixture
def sample_verification() -> SkillVerificationResult:
    return SkillVerificationResult(
        directly_evidenced=["Python", "crewAI", "FastAPI", "Docker"],
        inferred_with_confidence=[
            InferredSkill(
                skill="LangChain",
                confidence="high",
                reason="Direct framework adjacency to crewAI",
            )
        ],
        weak_inferences_to_flag=[],
    )


@pytest.fixture
def sample_gaps() -> GapEvaluation:
    return GapEvaluation(
        technical_depth=85,
        seniority_alignment=80,
        skill_adjacency_coverage=90,
        production_readiness=85,
        rationale="Strong technical depth with direct framework experience.",
    )


@pytest.fixture
def mock_provider(
    sample_candidate, sample_hybrid_score, sample_verification, sample_gaps
) -> _MockProvider:
    return _MockProvider(
        candidate=sample_candidate,
        hybrid_score=sample_hybrid_score,
        verification=sample_verification,
        gaps=sample_gaps,
        recruiter_brief="recruiter brief content",
    )


# ---------- 1. Contract & Schema Tests ----------


class TestCandidateEvaluationResultContract:
    def test_valid_evaluation_result(
        self, sample_candidate, sample_hybrid_score, sample_verification, sample_gaps
    ):
        result = CandidateEvaluationResult(
            candidate=sample_candidate,
            hybrid_score=sample_hybrid_score,
            verification=sample_verification,
            gaps=sample_gaps,
            recruiter_brief="Strong candidate recommended for L1 screen.",
            overall_score=85.0,
            fitment_level="High Match",
            evaluation_score=85.0,
            similar_candidates=[
                SimilarCandidate(candidate_name="Ava Chen", similarity=0.82, years_experience=3.5)
            ],
            tokens_used=1250,
            latency_seconds=3.2,
            source_file="jordan_ellis.pdf",
            raw_text_truncated=False,
            ranking_version="1.0.0",
        )
        assert result.candidate.candidate_name == "Jordan Ellis"
        assert result.overall_score == 85.0
        assert result.fitment_level == "High Match"
        assert len(result.similar_candidates) == 1
        assert result.tokens_used == 1250
        assert result.latency_seconds == 3.2
        assert result.source_file == "jordan_ellis.pdf"
        assert result.raw_text_truncated is False
        assert result.ranking_version == "1.0.0"

    def test_score_bounds(
        self, sample_candidate, sample_hybrid_score, sample_verification, sample_gaps
    ):
        with pytest.raises(ValidationError):
            CandidateEvaluationResult(
                candidate=sample_candidate,
                hybrid_score=sample_hybrid_score,
                verification=sample_verification,
                gaps=sample_gaps,
                recruiter_brief="brief",
                overall_score=105.0,  # invalid: > 100.0
                fitment_level="High Match",
                tokens_used=100,
                latency_seconds=1.0,
                source_file="file.pdf",
                ranking_version="1.0.0",
            )

        with pytest.raises(ValidationError):
            CandidateEvaluationResult(
                candidate=sample_candidate,
                hybrid_score=sample_hybrid_score,
                verification=sample_verification,
                gaps=sample_gaps,
                recruiter_brief="brief",
                overall_score=-5.0,  # invalid: < 0.0
                fitment_level="Low Match",
                tokens_used=100,
                latency_seconds=1.0,
                source_file="file.pdf",
                ranking_version="1.0.0",
            )

    def test_negative_tokens_or_latency_rejected(
        self, sample_candidate, sample_hybrid_score, sample_verification, sample_gaps
    ):
        with pytest.raises(ValidationError):
            CandidateEvaluationResult(
                candidate=sample_candidate,
                hybrid_score=sample_hybrid_score,
                verification=sample_verification,
                gaps=sample_gaps,
                recruiter_brief="brief",
                overall_score=75.0,
                fitment_level="Moderate Match",
                tokens_used=-10,  # invalid
                latency_seconds=1.0,
                source_file="file.pdf",
                ranking_version="1.0.0",
            )


# ---------- 2. Orchestration & Sequencing Tests ----------


class TestCandidatePipelineOrchestration:
    def test_evaluate_calls_pipeline_stages_in_order(
        self, mock_provider, sample_candidate
    ):
        pipeline = CandidatePipeline(provider=mock_provider)
        result = pipeline.evaluate(
            "candidate.pdf",
            "Seeking AI Engineer with Python and crewAI",
            include_similar_candidates=True,
        )

        expected_order = [
            "extract_text",
            "parse_resume",
            "compute_score",
            "find_similar",
            "upsert_vector",
            "verify_skills",
            "evaluate_gaps",
            "generate_brief",
        ]
        assert mock_provider._call_order == expected_order
        assert isinstance(result, CandidateEvaluationResult)
        assert result.candidate.candidate_name == "Jordan Ellis"
        assert result.source_file == "candidate.pdf"

    def test_pre_extracted_target_skills_avoids_re_extraction(
        self, mock_provider, monkeypatch
    ):
        from src.skills_graph import extract_target_skills

        original_extract = extract_target_skills
        skill_extract_called = False

        def mock_extract_skills(jd):
            nonlocal skill_extract_called
            skill_extract_called = True
            return original_extract(jd)

        # Patch extract_target_skills in the pipeline module
        import src.pipeline as pipeline_module

        monkeypatch.setattr(pipeline_module, "extract_target_skills", mock_extract_skills)

        pipeline = CandidatePipeline(provider=mock_provider)
        result = pipeline.evaluate(
            "candidate.pdf",
            "JD text",
            target_skills=["Python", "FastAPI"],
            include_similar_candidates=False,
        )

        assert skill_extract_called is False
        assert result.similar_candidates == []


# ---------- 3. Error Propagation Tests ----------


class TestCandidatePipelineErrorPropagation:
    def test_parsing_error_propagates(self, mock_provider):
        mock_provider.inject_error("extract_text", ParsingError("Could not open PDF file"))
        pipeline = CandidatePipeline(provider=mock_provider)
        with pytest.raises(ParsingError, match="Could not open PDF"):
            pipeline.evaluate("corrupt.pdf", "JD text")

    def test_groq_not_configured_propagates(self, mock_provider):
        mock_provider.inject_error(
            "parse_resume", GroqNotConfiguredError("GROQ_API_KEY is not set")
        )
        pipeline = CandidatePipeline(provider=mock_provider)
        with pytest.raises(GroqNotConfiguredError, match="GROQ_API_KEY"):
            pipeline.evaluate("candidate.pdf", "JD text")

    def test_agent_output_error_propagates(self, mock_provider):
        mock_provider.inject_error(
            "verify_skills",
            AgentOutputError("Skill verification agent returned malformed JSON"),
        )
        pipeline = CandidatePipeline(provider=mock_provider)
        with pytest.raises(AgentOutputError, match="malformed JSON"):
            pipeline.evaluate("candidate.pdf", "JD text")

    def test_groq_transient_error_propagates(self, mock_provider):
        mock_provider.inject_error(
            "parse_resume",
            GroqTransientError("Groq call failed after 4 attempt(s): RateLimitError"),
        )
        pipeline = CandidatePipeline(provider=mock_provider)
        with pytest.raises(GroqTransientError, match="RateLimitError"):
            pipeline.evaluate("candidate.pdf", "JD text")


# ---------- 4. Deterministic Ranking Delegation ----------


class TestRankingDelegation:
    def test_ranking_delegated_to_custom_ranking_engine(
        self, mock_provider, sample_candidate, sample_hybrid_score, sample_verification, sample_gaps
    ):
        custom_engine = RankingEngine(version="2.0.0-test")
        pipeline = CandidatePipeline(
            ranking_engine=custom_engine,
            provider=mock_provider,
        )
        result = pipeline.evaluate("candidate.pdf", "JD text")

        assert result.ranking_version == "2.0.0-test"
        # gaps average: (85 + 80 + 90 + 85) / 4 = 85.0
        assert result.overall_score == 85.0
        assert result.fitment_level == "High Match"


# ---------- 5. Concurrency & Batch Safety ----------


class TestPipelineConcurrency:
    def test_concurrent_evaluate_calls_in_thread_pool(
        self, sample_candidate, sample_hybrid_score, sample_verification, sample_gaps
    ):
        def make_provider(text):
            cand = ExtractedResume(
                candidate_name=f"Candidate {text}",
                skills=["Python"],
                years_experience=3.0,
                education="BSc",
            )
            return _MockProvider(
                candidate=cand,
                hybrid_score=sample_hybrid_score,
                verification=sample_verification,
                gaps=sample_gaps,
                recruiter_brief="brief",
            )

        files = [f"candidate_{i}.pdf" for i in range(8)]
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(
                executor.map(
                    lambda f: CandidatePipeline(provider=make_provider(f)).evaluate(
                        f, "JD text", target_skills=["Python"]
                    ),
                    files,
                )
            )

        assert len(results) == 8
        assert [r.source_file for r in results] == files
        assert [r.candidate.candidate_name for r in results] == [
            f"Candidate {f}" for f in files
        ]


# ---------- 6. Architectural Boundary Tests ----------


class TestArchitecturalBoundaries:
    def test_pipeline_does_not_import_gradio(self):
        pipeline_mod = sys.modules.get("src.pipeline")
        if pipeline_mod is None:
            import src.pipeline as pipeline_mod

        assert "gradio" not in pipeline_mod.__dict__

    def test_agents_does_not_import_parsing_get_groq_client(self):
        import src.agents as agents_mod

        # Verify agents imports get_groq_client from src.llm, not parsing
        assert agents_mod.get_groq_client.__module__ == "src.llm"
