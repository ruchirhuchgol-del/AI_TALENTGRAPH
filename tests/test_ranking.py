"""Unit and integration tests for the deterministic RankingEngine (P1).

Validates CandidateRankResult contracts, score normalization, fitment classification,
determinism, sorting, and architectural independence from UI/LLM/database layers.
"""

import sys

import pytest
from pydantic import ValidationError

from src.ranking import (
    FITMENT_HIGH_MIN,
    FITMENT_MODERATE_MIN,
    RANKING_VERSION,
    CandidateRankResult,
    RankingEngine,
    classify_fitment,
)
from src.schemas import (
    ExtractedResume,
    GapEvaluation,
    HybridScore,
    InferredSkill,
    SkillVerificationResult,
)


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


# ---------- Contract & Schema Validation ----------

class TestCandidateRankResultContract:
    def test_valid_rank_result_instantiates(
        self, sample_candidate, sample_hybrid_score, sample_verification, sample_gaps
    ):
        result = CandidateRankResult(
            candidate=sample_candidate,
            hybrid_score=sample_hybrid_score,
            verification=sample_verification,
            gaps=sample_gaps,
            recruiter_brief="Strong candidate recommended for L1 screen.",
            overall_score=78.0,
            fitment_level="Moderate Match",
            evaluation_score=85.0,
            ranking_version=RANKING_VERSION,
        )
        assert result.candidate.candidate_name == "Jordan Ellis"
        assert result.overall_score == 78.0
        assert result.fitment_level == "Moderate Match"
        assert result.ranking_version == RANKING_VERSION

    def test_minimal_result_with_optional_fields_as_none(
        self, sample_candidate, sample_hybrid_score
    ):
        result = CandidateRankResult(
            candidate=sample_candidate,
            hybrid_score=sample_hybrid_score,
            overall_score=78.0,
            fitment_level="Moderate Match",
        )
        assert result.verification is None
        assert result.gaps is None
        assert result.recruiter_brief is None
        assert result.evaluation_score is None
        assert result.ranking_version == RANKING_VERSION

    def test_score_out_of_bounds_rejected(self, sample_candidate, sample_hybrid_score):
        with pytest.raises(ValidationError):
            CandidateRankResult(
                candidate=sample_candidate,
                hybrid_score=sample_hybrid_score,
                overall_score=105.0,
                fitment_level="High Match",
            )

        with pytest.raises(ValidationError):
            CandidateRankResult(
                candidate=sample_candidate,
                hybrid_score=sample_hybrid_score,
                overall_score=-5.0,
                fitment_level="Low Match",
            )


# ---------- Deterministic Ranking Engine Mechanics ----------

class TestRankingEngineMechanics:
    def test_rank_candidate_normalizes_and_bounds_correctly(
        self, sample_candidate
    ):
        engine = RankingEngine()

        # Boundary 0.0 -> 0.0
        score_zero = HybridScore(
            cosine_similarity=0.0,
            graph_adjacency_score=0.0,
            hybrid_score=0.0,
        )
        assert engine.rank_candidate(sample_candidate, score_zero) == 0.0

        # Boundary 1.0 -> 100.0
        score_one = HybridScore(
            cosine_similarity=1.0,
            graph_adjacency_score=1.0,
            hybrid_score=1.0,
        )
        assert engine.rank_candidate(sample_candidate, score_one) == 100.0

        # Midpoint 0.785 -> 78.5
        score_mid = HybridScore(
            cosine_similarity=0.8,
            graph_adjacency_score=0.77,
            hybrid_score=0.785,
        )
        assert engine.rank_candidate(sample_candidate, score_mid) == 78.5

    def test_determinism_repeated_calls_identical(
        self, sample_candidate, sample_hybrid_score
    ):
        engine = RankingEngine()
        results = [
            engine.rank_candidate(sample_candidate, sample_hybrid_score)
            for _ in range(50)
        ]
        assert len(set(results)) == 1
        assert results[0] == 78.0

    def test_ranking_consistency_higher_hybrid_scores_higher(
        self, sample_candidate
    ):
        engine = RankingEngine()
        score_high = HybridScore(
            cosine_similarity=0.90,
            graph_adjacency_score=0.90,
            hybrid_score=0.90,
        )
        score_low = HybridScore(
            cosine_similarity=0.70,
            graph_adjacency_score=0.70,
            hybrid_score=0.70,
        )

        rank_high = engine.rank_candidate(sample_candidate, score_high)
        rank_low = engine.rank_candidate(sample_candidate, score_low)
        assert rank_high > rank_low
        assert rank_high == 90.0
        assert rank_low == 70.0


# ---------- Fitment Classification ----------

class TestFitmentClassification:
    def test_fitment_tiers(self):
        # High Match >= 82
        assert classify_fitment(100.0) == "High Match"
        assert classify_fitment(FITMENT_HIGH_MIN) == "High Match"
        assert classify_fitment(82.0) == "High Match"

        # Moderate Match: 60.0 <= score < 82.0
        assert classify_fitment(81.9) == "Moderate Match"
        assert classify_fitment(FITMENT_MODERATE_MIN) == "Moderate Match"
        assert classify_fitment(60.0) == "Moderate Match"

        # Low Match: < 60.0
        assert classify_fitment(59.9) == "Low Match"
        assert classify_fitment(0.0) == "Low Match"


# ---------- Result Construction & Sorting ----------

class TestRankingEngineBuildAndSort:
    def test_build_result_constructs_complete_record(
        self, sample_candidate, sample_hybrid_score, sample_verification, sample_gaps
    ):
        engine = RankingEngine(version="1.0.0")
        result = engine.build_result(
            candidate=sample_candidate,
            hybrid_score=sample_hybrid_score,
            verification=sample_verification,
            gaps=sample_gaps,
            recruiter_brief="Brief text",
        )

        assert isinstance(result, CandidateRankResult)
        assert result.overall_score == 78.0
        assert result.fitment_level == "Moderate Match"
        # gaps average: (85 + 80 + 90 + 85) / 4 = 85.0
        assert result.evaluation_score == 85.0
        assert result.ranking_version == "1.0.0"

    def test_sort_results_orders_descending(
        self, sample_candidate
    ):
        engine = RankingEngine()
        r1 = CandidateRankResult(
            candidate=sample_candidate,
            hybrid_score=HybridScore(cosine_similarity=0.5, graph_adjacency_score=0.5, hybrid_score=0.5),
            overall_score=50.0,
            fitment_level="Low Match",
        )
        r2 = CandidateRankResult(
            candidate=sample_candidate,
            hybrid_score=HybridScore(cosine_similarity=0.9, graph_adjacency_score=0.9, hybrid_score=0.9),
            overall_score=90.0,
            fitment_level="High Match",
        )
        r3 = CandidateRankResult(
            candidate=sample_candidate,
            hybrid_score=HybridScore(cosine_similarity=0.7, graph_adjacency_score=0.7, hybrid_score=0.7),
            overall_score=70.0,
            fitment_level="Moderate Match",
        )

        sorted_res = engine.sort_results([r1, r2, r3])
        assert [r.overall_score for r in sorted_res] == [90.0, 70.0, 50.0]


# ---------- Architectural Independence ----------

class TestArchitecturalIndependence:
    def test_ranking_engine_has_no_disallowed_imports(self):
        ranking_module = sys.modules["src.ranking"]
        disallowed = ["gradio", "groq", "qdrant_client", "pymupdf", "docx"]
        for mod in disallowed:
            assert mod not in ranking_module.__dict__, f"src.ranking must not import {mod}"
