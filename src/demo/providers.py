"""Evaluation providers: Live and Demo.

The EvaluationProvider protocol defines the interface that CandidatePipeline
uses for all LLM-dependent and retrieval-dependent operations.  Live
provider delegates to the real Groq API and Qdrant index; Demo provider
returns deterministic fixtures without any external calls.

This abstraction keeps ``CandidatePipeline`` free of ``if demo_mode:``
branches — the pipeline always calls the same provider interface.
"""

from __future__ import annotations

import os
from typing import Protocol, runtime_checkable

from ..parsing import extract_resume_text, parse_resume_with_groq
from ..retrieval import compute_hybrid_score, similar_candidates_summary, upsert_candidate
from ..schemas import (
    ExtractedResume,
    GapEvaluation,
    HybridScore,
    SimilarCandidate,
    SkillVerificationResult,
)


@runtime_checkable
class EvaluationProvider(Protocol):
    """Interface for the LLM/retrieval operations that CandidatePipeline
    delegates to.  Both LiveEvaluationProvider and DemoEvaluationProvider
    satisfy this protocol."""

    def extract_text(self, resume_path: str) -> str: ...
    def parse_resume(self, raw_text: str) -> ExtractedResume: ...
    def compute_score(
        self,
        candidate: ExtractedResume,
        job_description: str,
        target_skills: list[str],
    ) -> tuple[HybridScore, list[float]]: ...
    def find_similar(
        self,
        candidate_vector: list[float],
        limit: int = 5,
    ) -> list[SimilarCandidate]: ...
    def upsert_vector(
        self,
        vector: list[float],
        candidate: ExtractedResume,
    ) -> int: ...
    def verify_skills(
        self,
        candidate: ExtractedResume,
        score: HybridScore,
        job_description: str,
    ) -> SkillVerificationResult: ...
    def evaluate_gaps(
        self,
        candidate: ExtractedResume,
        score: HybridScore,
        verification: SkillVerificationResult,
        job_description: str,
    ) -> GapEvaluation: ...
    def generate_brief(
        self,
        candidate: ExtractedResume,
        verification: SkillVerificationResult,
        gaps: GapEvaluation,
    ) -> str: ...
    def is_demo(self) -> bool: ...


class LiveEvaluationProvider:
    """Delegates to real Groq API and Qdrant vector index.
    All methods are synchronous — no async redesign."""

    def extract_text(self, resume_path: str) -> str:
        return extract_resume_text(resume_path)

    def parse_resume(self, raw_text: str) -> ExtractedResume:
        return parse_resume_with_groq(raw_text)

    def compute_score(
        self,
        candidate: ExtractedResume,
        job_description: str,
        target_skills: list[str],
    ) -> tuple[HybridScore, list[float]]:
        return compute_hybrid_score(candidate, job_description, target_skills)

    def find_similar(
        self,
        candidate_vector: list[float],
        limit: int = 5,
    ) -> list[SimilarCandidate]:
        return similar_candidates_summary(candidate_vector, limit=limit)

    def upsert_vector(
        self,
        vector: list[float],
        candidate: ExtractedResume,
    ) -> int:
        return upsert_candidate(vector=vector, candidate=candidate)

    def verify_skills(
        self,
        candidate: ExtractedResume,
        score: HybridScore,
        job_description: str,
    ) -> SkillVerificationResult:
        from ..agents import agent_skill_verification
        return agent_skill_verification(candidate, score, job_description)

    def evaluate_gaps(
        self,
        candidate: ExtractedResume,
        score: HybridScore,
        verification: SkillVerificationResult,
        job_description: str,
    ) -> GapEvaluation:
        from ..agents import agent_gap_evaluation
        return agent_gap_evaluation(candidate, score, verification, job_description)

    def generate_brief(
        self,
        candidate: ExtractedResume,
        verification: SkillVerificationResult,
        gaps: GapEvaluation,
    ) -> str:
        from ..agents import agent_recruiter_brief
        return agent_recruiter_brief(candidate, verification, gaps)

    def is_demo(self) -> bool:
        return False


class DemoEvaluationProvider:
    """Returns deterministic fixtures without any external calls.
    NEVER invokes Groq — the entire evaluation path is synthetic.
    The candidate name is always suffixed with '(Demo)' so the UI
    output is unambiguously synthetic."""

    def __init__(self, tier: str = "strong") -> None:
        from .fixtures import get_demo_profile
        self._profile = get_demo_profile(tier)
        self._tier = tier

    def extract_text(self, resume_path: str) -> str:
        """Returns a synthetic resume text — no PDF parsing needed."""
        c = self._profile["candidate"]
        return (
            f"Name: {c.candidate_name}\n"
            f"Skills: {', '.join(c.skills)}\n"
            f"Experience: {c.years_experience} years\n"
            f"Education: {c.education}\n"
            f"Metrics: {'; '.join(c.verifiable_metrics)}"
        )

    def parse_resume(self, raw_text: str) -> ExtractedResume:
        """Returns the deterministic candidate fixture."""
        return self._profile["candidate"]

    def compute_score(
        self,
        candidate: ExtractedResume,
        job_description: str,
        target_skills: list[str],
    ) -> tuple[HybridScore, list[float]]:
        """Returns the deterministic hybrid score fixture."""
        score = self._profile["hybrid_score"]
        # Return a synthetic vector (cosine similarity is baked into the fixture)
        dim = 384  # MiniLM-L6-v2 dimension
        vec = [score.cosine_similarity / dim] * dim
        return score, vec

    def find_similar(
        self,
        candidate_vector: list[float],
        limit: int = 5,
    ) -> list[SimilarCandidate]:
        """Returns an empty list — no similar candidates in demo mode."""
        return []

    def upsert_vector(
        self,
        vector: list[float],
        candidate: ExtractedResume,
    ) -> int:
        """Returns a synthetic point ID — no Qdrant call."""
        return 999_999

    def verify_skills(
        self,
        candidate: ExtractedResume,
        score: HybridScore,
        job_description: str,
    ) -> SkillVerificationResult:
        """Returns the deterministic Agent 2 fixture."""
        return self._profile["verification"]

    def evaluate_gaps(
        self,
        candidate: ExtractedResume,
        score: HybridScore,
        verification: SkillVerificationResult,
        job_description: str,
    ) -> GapEvaluation:
        """Returns the deterministic Agent 3 fixture."""
        return self._profile["gaps"]

    def generate_brief(
        self,
        candidate: ExtractedResume,
        verification: SkillVerificationResult,
        gaps: GapEvaluation,
    ) -> str:
        """Returns the deterministic Agent 4 fixture."""
        return self._profile["recruiter_brief"]

    def is_demo(self) -> bool:
        return True


def create_provider(tier: str = "strong") -> EvaluationProvider:
    """Factory: returns DemoEvaluationProvider for demo mode,
    LiveEvaluationProvider for live mode.

    The tier parameter only affects DemoEvaluationProvider;
    LiveEvaluationProvider ignores it.

    Reads EXECUTION_MODE from the environment each time (rather than
    using the cached settings singleton) so tests can monkeypatch
    the env var to switch modes.
    """
    exec_mode = os.environ.get("EXECUTION_MODE", "live").strip().lower()
    if exec_mode == "demo":
        return DemoEvaluationProvider(tier=tier)
    return LiveEvaluationProvider()
