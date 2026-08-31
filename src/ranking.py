"""Deterministic Ranking Engine and evaluation contracts.

Separates deterministic retrieval-based candidate scoring from LLM qualitative evaluation.
LLM agents (Agents 2-4) provide verification, dimensional gap analysis, and narrative briefs,
while RankingEngine provides the deterministic ranking authority.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .schemas import ExtractedResume, GapEvaluation, HybridScore, SkillVerificationResult

RANKING_VERSION = "1.0.0"

# Fitment-level buckets matching existing repository conventions in src/ui.py:
# >= FITMENT_HIGH_MIN (82) is High Match, >= FITMENT_MODERATE_MIN (60) is Moderate Match,
# below is Low Match.
FITMENT_HIGH_MIN = 82
FITMENT_MODERATE_MIN = 60

FitmentLevel = Literal["High Match", "Moderate Match", "Low Match"]


def classify_fitment(score: float) -> FitmentLevel:
    """Deterministically classifies a 0-100 score into fitment tiers."""
    if score >= FITMENT_HIGH_MIN:
        return "High Match"
    if score >= FITMENT_MODERATE_MIN:
        return "Moderate Match"
    return "Low Match"


class CandidateRankResult(BaseModel):
    """Validated aggregation contract representing a candidate's complete ranking & evaluation."""

    candidate: ExtractedResume
    hybrid_score: HybridScore | None = None
    verification: SkillVerificationResult | None = None
    gaps: GapEvaluation | None = None
    recruiter_brief: str | None = None
    overall_score: float = Field(ge=0.0, le=100.0, description="Deterministic match score on a 0-100 scale")
    fitment_level: FitmentLevel = Field(description="Deterministic match classification")
    evaluation_score: float | None = Field(
        default=None, ge=0.0, le=100.0, description="Optional qualitative score from Agent 3 evaluation dimensions"
    )
    ranking_version: str = Field(default=RANKING_VERSION, description="Version of the ranking algorithm")


class RankingEngine:
    """Deterministic ranking engine.

    Computes bounded, deterministic ranking scores directly from retrieval signals
    (HybridScore / cosine + graph adjacency) with zero external API / database / UI dependencies.
    """

    def __init__(self, version: str = RANKING_VERSION) -> None:
        self.version = version

    def rank_candidate(
        self,
        candidate: ExtractedResume,
        hybrid_score: HybridScore | None,
    ) -> float:
        """Converts the normalized [0, 1] hybrid retrieval score into a 0-100 deterministic rank score."""
        if hybrid_score is None:
            return 0.0
        raw = hybrid_score.hybrid_score * 100.0
        clamped = max(0.0, min(100.0, raw))
        return round(clamped, 1)

    def classify_fitment(self, score: float) -> FitmentLevel:
        """Classifies a numeric score into a FitmentLevel."""
        return classify_fitment(score)

    def calculate_evaluation_score(self, gaps: GapEvaluation | None) -> float | None:
        """Calculates the unweighted mean of Agent 3's 4 evaluation dimensions (if available)."""
        if gaps is None:
            return None
        dimensions = (
            gaps.technical_depth,
            gaps.seniority_alignment,
            gaps.skill_adjacency_coverage,
            gaps.production_readiness,
        )
        return round(sum(dimensions) / len(dimensions), 1)

    def build_result(
        self,
        candidate: ExtractedResume,
        hybrid_score: HybridScore | None = None,
        verification: SkillVerificationResult | None = None,
        gaps: GapEvaluation | None = None,
        recruiter_brief: str | None = None,
        overall_score: float | None = None,
    ) -> CandidateRankResult:
        """Constructs a validated CandidateRankResult.

        If overall_score is not explicitly provided, it is computed deterministically
        from hybrid_score via rank_candidate().
        """
        if overall_score is None:
            score = self.rank_candidate(candidate, hybrid_score)
        else:
            score = max(0.0, min(100.0, float(overall_score)))

        fitment = self.classify_fitment(score)
        eval_score = self.calculate_evaluation_score(gaps)

        return CandidateRankResult(
            candidate=candidate,
            hybrid_score=hybrid_score,
            verification=verification,
            gaps=gaps,
            recruiter_brief=recruiter_brief,
            overall_score=score,
            fitment_level=fitment,
            evaluation_score=eval_score,
            ranking_version=self.version,
        )

    def sort_results(
        self,
        results: list[CandidateRankResult],
        reverse: bool = True,
    ) -> list[CandidateRankResult]:
        """Sorts a list of CandidateRankResult objects by overall_score."""
        return sorted(results, key=lambda r: r.overall_score, reverse=reverse)


default_ranking_engine = RankingEngine()
