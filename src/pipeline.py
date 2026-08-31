"""Unified Candidate Evaluation Pipeline application service.

Encapsulates document text extraction, schema parsing, target skill extraction,
hybrid vector & graph scoring, LLM agent analysis, and deterministic ranking
into a single headless orchestration interface.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from .observability import calls_for_candidate, set_candidate_label
from .parsing import resume_text_truncation_warning
from .ranking import (
    RANKING_VERSION,
    CandidateRankResult,
    RankingEngine,
    default_ranking_engine,
)
from .schemas import (
    EvaluationTelemetry,
    ExtractedResume,
    GapEvaluation,
    GroqTransientError,
    HybridScore,
    SimilarCandidate,
    SkillVerificationResult,
)
from .skills_graph import extract_target_skills

if TYPE_CHECKING:
    from .demo.providers import EvaluationProvider
    from .persistence.repositories import EvaluationStore


class CandidateEvaluationResult(BaseModel):
    """Structured application-level candidate evaluation result."""

    candidate: ExtractedResume
    hybrid_score: HybridScore
    verification: SkillVerificationResult
    gaps: GapEvaluation
    recruiter_brief: str

    overall_score: float = Field(ge=0.0, le=100.0, description="Match score on a 0-100 scale")
    fitment_level: str = Field(description="Deterministic match classification")
    evaluation_score: float | None = Field(
        default=None, ge=0.0, le=100.0,
        description="Qualitative evaluation score from Agent 3 dimensions",
    )

    similar_candidates: list[SimilarCandidate] = Field(
        default_factory=list,
        description="Similar candidates retrieved from vector store",
    )

    tokens_used: int = Field(ge=0, description="Total Groq tokens used across all pipeline calls")
    latency_seconds: float = Field(ge=0.0, description="Total wall time across all pipeline calls")

    source_file: str = Field(description="Original filename or path of the evaluated resume")
    raw_text_truncated: bool = Field(
        default=False, description="Whether raw text was truncated prior to LLM parsing",
    )
    ranking_version: str = Field(default=RANKING_VERSION, description="Version of the ranking engine")
    telemetry: EvaluationTelemetry | None = Field(
        default=None, description="Structured telemetry for this evaluation",
    )


def _collect_provenance() -> dict:
    """Collects reproducibility metadata for the current evaluation."""
    from . import __version__
    from .config import settings
    from .retrieval import EMBEDDING_DIM
    from .skills_graph import build_skill_graph

    graph = build_skill_graph()
    return {
        "pipeline_version": __version__,
        "ranking_version": RANKING_VERSION,
        "llm_model": settings.groq_model,
        "llm_temperature": settings.groq_temperature,
        "embedding_model": settings.embedding_model,
        "embedding_dim": EMBEDDING_DIM,
        "hybrid_alpha": settings.hybrid_alpha,
        "skill_graph_nodes": graph.number_of_nodes(),
        "skill_graph_edges": graph.number_of_edges(),
        "groq_retry_attempts": settings.groq_retry_attempts,
        "configuration_snapshot": {
            "groq_model": settings.groq_model,
            "groq_temperature": settings.groq_temperature,
            "embedding_model": settings.embedding_model,
            "hybrid_alpha": settings.hybrid_alpha,
            "max_parse_retries": settings.max_parse_retries,
            "batch_concurrency": settings.batch_concurrency,
            "groq_retry_attempts": settings.groq_retry_attempts,
            "groq_retry_base_delay": settings.groq_retry_base_delay,
        },
    }


_GROQ_COST_PER_1K_TOKENS: dict[str, float] = {
    "llama-3.3-70b-versatile": 0.059,
}


def _estimate_cost(tokens_total: int, model: str) -> float:
    """Estimates USD cost of a Groq call based on token count."""
    rate = _GROQ_COST_PER_1K_TOKENS.get(model, 0.0)
    return round((tokens_total / 1000.0) * rate, 6)


class _StageTimer:
    """Stage-level timer for pipeline telemetry."""

    def __init__(self) -> None:
        self._timings: list[tuple[str, float]] = []

    def stage(self, name: str):
        return _StageContext(self, name)

    def get_timings(self) -> list:
        from .schemas import StageTiming
        return [StageTiming(stage=name, elapsed_seconds=elapsed)
                for name, elapsed in self._timings]

    def record(self, name: str, elapsed: float) -> None:
        self._timings.append((name, elapsed))


class _StageContext:
    def __init__(self, timer: _StageTimer, name: str) -> None:
        self._timer = timer
        self._name = name
        self._start: float = 0.0

    def __enter__(self):
        self._start = time.monotonic()
        return self

    def __exit__(self, *args):
        elapsed = time.monotonic() - self._start
        self._timer.record(self._name, elapsed)
        return False


def _classify_failure_stage(exc: Exception) -> str:
    """Classifies an exception into a pipeline stage name."""
    from .schemas import (
        AgentOutputError,
        GroqNotConfiguredError,
        ParsingError,
    )
    if isinstance(exc, ParsingError):
        return "parse_resume"
    if isinstance(exc, GroqNotConfiguredError):
        return "groq_config"
    if isinstance(exc, AgentOutputError):
        msg = str(exc).lower()
        if "skill verification" in msg:
            return "agent_skill_verification"
        if "gap evaluation" in msg:
            return "agent_gap_evaluation"
        return "agent_output"
    if isinstance(exc, GroqTransientError):
        return "groq_transient"
    return "unknown"


class CandidatePipeline:
    """Headless backend application service orchestrating candidate evaluation."""

    def __init__(
        self,
        ranking_engine: RankingEngine | None = None,
        evaluation_store: EvaluationStore | None = None,
        provider: EvaluationProvider | None = None,
    ) -> None:
        self.ranking_engine = ranking_engine or default_ranking_engine
        self.evaluation_store = evaluation_store
        self._provider_override = provider

    @property
    def provider(self):
        """Returns the active evaluation provider."""
        if self._provider_override is not None:
            return self._provider_override
        from .demo.providers import create_provider
        return create_provider()

    @property
    def is_demo(self) -> bool:
        return self.provider.is_demo()

    def evaluate(
        self,
        resume_path: str,
        job_description: str,
        *,
        target_skills: list[str] | None = None,
        include_similar_candidates: bool = False,
    ) -> CandidateEvaluationResult:
        """Evaluates a single candidate resume against a job description."""
        return self._evaluate_with_timeout(
            resume_path, job_description,
            target_skills=target_skills,
            include_similar_candidates=include_similar_candidates,
        )

    def _evaluate_with_timeout(
        self,
        resume_path: str,
        job_description: str,
        *,
        target_skills: list[str] | None = None,
        include_similar_candidates: bool = False,
    ) -> CandidateEvaluationResult:
        """Wraps _evaluate_impl with a pipeline-level timeout."""
        from .config import settings

        if self.is_demo:
            return self._evaluate_impl(
                resume_path, job_description,
                target_skills=target_skills,
                include_similar_candidates=include_similar_candidates,
            )

        timeout = settings.pipeline_timeout_seconds
        result_holder: list = []

        def _target():
            try:
                result_holder.append(
                    self._evaluate_impl(
                        resume_path, job_description,
                        target_skills=target_skills,
                        include_similar_candidates=include_similar_candidates,
                    )
                )
            except Exception as exc:  # noqa: BLE001 — capture for re-raise
                result_holder.append(exc)

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_target)
            try:
                future.result(timeout=timeout)
            except FuturesTimeoutError:
                raise GroqTransientError(
                    f"Pipeline timed out after {timeout}s — "
                    "a Groq call or provider step took too long."
                ) from None

        if result_holder and isinstance(result_holder[0], Exception):
            raise result_holder[0]
        return result_holder[0]

    def _evaluate_impl(
        self,
        resume_path: str,
        job_description: str,
        *,
        target_skills: list[str] | None = None,
        include_similar_candidates: bool = False,
    ) -> CandidateEvaluationResult:
        """Core evaluation logic — called by evaluate() which adds timeout."""
        import hashlib

        from . import __version__
        from .config import settings

        source_name = os.path.basename(resume_path)
        set_candidate_label(source_name)

        active_provider = self.provider

        stage_timer = _StageTimer()
        eval_start = time.monotonic()
        telemetry = EvaluationTelemetry(
            candidate_name="",
            source_file=source_name,
            pipeline_version=__version__,
            ranking_version=RANKING_VERSION,
            execution_mode="demo" if active_provider.is_demo() else "live",
            started_at=eval_start,
        )

        provenance = _collect_provenance() if self.evaluation_store else None
        evaluation_id: str | None = None
        qdrant_point_id: int | None = None

        with stage_timer.stage("resume_extraction"):
            raw_text = active_provider.extract_text(resume_path)

        with stage_timer.stage("resume_parsing"):
            candidate = active_provider.parse_resume(raw_text)
        telemetry.candidate_name = candidate.candidate_name

        if self.evaluation_store is not None:
            resume_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
            _candidate_row, evaluation = self.evaluation_store.begin_evaluation(
                candidate_name=candidate.candidate_name,
                resume_hash=resume_hash,
                job_description_text=job_description,
                source_file=source_name,
            )
            evaluation_id = evaluation.id
            telemetry.evaluation_id = evaluation_id
            self.evaluation_store.session.flush()

        try:
            with stage_timer.stage("target_skill_extraction"):
                if target_skills is None:
                    target_skills = extract_target_skills(job_description)

            with stage_timer.stage("hybrid_scoring"):
                score, cand_vec = active_provider.compute_score(
                    candidate, job_description, target_skills
                )

            similar: list[SimilarCandidate] = []
            if include_similar_candidates:
                with stage_timer.stage("similar_candidates"):
                    similar = active_provider.find_similar(cand_vec, limit=5)

            with stage_timer.stage("qdrant_upsert"):
                qdrant_point_id = active_provider.upsert_vector(cand_vec, candidate)

            with stage_timer.stage("agent_2_verification"):
                verification = active_provider.verify_skills(
                    candidate, score, job_description
                )

            with stage_timer.stage("agent_3_gap_evaluation"):
                gaps = active_provider.evaluate_gaps(
                    candidate, score, verification, job_description
                )

            with stage_timer.stage("agent_4_recruiter_brief"):
                recruiter_brief = active_provider.generate_brief(
                    candidate, verification, gaps
                )

            with stage_timer.stage("ranking"):
                eval_score = self.ranking_engine.calculate_evaluation_score(gaps)
                rank_result: CandidateRankResult = self.ranking_engine.build_result(
                    candidate=candidate,
                    hybrid_score=score,
                    verification=verification,
                    gaps=gaps,
                    recruiter_brief=recruiter_brief,
                    overall_score=eval_score,
                )

            records = calls_for_candidate(source_name)
            tokens_used = sum(r.tokens_total for r in records)
            latency_seconds = sum(r.elapsed_seconds for r in records)
            is_truncated = bool(resume_text_truncation_warning(raw_text))

            telemetry.completed_at = time.monotonic()
            telemetry.latency_seconds = telemetry.completed_at - eval_start
            telemetry.tokens_input = sum(r.tokens_in for r in records)
            telemetry.tokens_output = sum(r.tokens_out for r in records)
            telemetry.tokens_total = tokens_used
            telemetry.estimated_cost_usd = _estimate_cost(tokens_used, settings.groq_model)
            telemetry.stage_timings = stage_timer.get_timings()
            telemetry.status = "completed"

            result = CandidateEvaluationResult(
                candidate=candidate,
                hybrid_score=score,
                verification=verification,
                gaps=gaps,
                recruiter_brief=recruiter_brief,
                overall_score=rank_result.overall_score,
                fitment_level=rank_result.fitment_level,
                evaluation_score=rank_result.evaluation_score,
                similar_candidates=similar,
                tokens_used=tokens_used,
                latency_seconds=latency_seconds,
                source_file=source_name,
                raw_text_truncated=is_truncated,
                ranking_version=rank_result.ranking_version,
                telemetry=telemetry,
            )

            if self.evaluation_store is not None and evaluation_id is not None:
                self.evaluation_store.complete_evaluation(
                    evaluation_id, result,
                    qdrant_point_id=qdrant_point_id,
                    provenance=provenance,
                )
                self.evaluation_store.session.flush()

            return result

        except Exception as exc:
            telemetry.completed_at = time.monotonic()
            telemetry.latency_seconds = telemetry.completed_at - eval_start
            telemetry.status = "failed"
            telemetry.failed_stage = _classify_failure_stage(exc)
            telemetry.error_type = type(exc).__name__
            telemetry.error_message = str(exc)[:500]
            records = calls_for_candidate(source_name)
            telemetry.tokens_total = sum(r.tokens_total for r in records)
            telemetry.stage_timings = stage_timer.get_timings()

            if self.evaluation_store is not None and evaluation_id is not None:
                failed_stage = _classify_failure_stage(exc)
                try:
                    self.evaluation_store.fail_evaluation(
                        evaluation_id, exc, failed_stage
                    )
                    self.evaluation_store.session.flush()
                except Exception:  # noqa: BLE001 — last-resort
                    pass
            raise


default_pipeline = CandidatePipeline()
