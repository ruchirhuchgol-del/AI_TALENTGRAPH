"""Repository layer for evaluation persistence.

Provides CRUD operations and hash-based candidate deduplication.
All repositories operate on a single SQLAlchemy Session — callers
manage the session lifecycle (commit/rollback/close).
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from .database import Session
from .models import BatchRun, BatchRunStatus, Candidate, Evaluation, EvaluationStatus

logger = logging.getLogger(__name__)


def sha256_hex(text: str) -> str:
    """Deterministic SHA-256 hash of a string, used for candidate deduplication
    and JD identity."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------- Candidate ----------


class CandidateRepository:
    """Handles candidate identity and deduplication."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_or_create(self, name: str, resume_hash: str) -> Candidate:
        """Returns existing candidate by resume_hash, or creates a new one.

        Deduplication rule: same resume text (and thus same hash) → same
        candidate_id. Re-uploading the same resume creates a new Evaluation
        (linked to the same Candidate), not a new Candidate row.

        Thread-safe: handles the race where two threads both find no
        existing candidate and both try to insert — the second insert
        raises IntegrityError, which triggers a retry of the select.
        """
        existing = self.session.execute(
            select(Candidate).where(Candidate.resume_hash == resume_hash)
        ).scalar_one_or_none()

        if existing is not None:
            # Update name if it changed (e.g. the LLM extracted a different
            # spelling on a re-upload with a new model version).
            if existing.name != name:
                existing.name = name
            return existing

        candidate = Candidate(name=name, resume_hash=resume_hash)
        self.session.add(candidate)
        try:
            self.session.flush()  # assign the ID
        except IntegrityError:
            # Another thread inserted the same resume_hash between our
            # select and our insert.  Roll back the failed insert and
            # re-fetch the winner.
            self.session.rollback()
            existing = self.session.execute(
                select(Candidate).where(Candidate.resume_hash == resume_hash)
            ).scalar_one()
            if existing.name != name:
                existing.name = name
            return existing
        return candidate

    def get_by_id(self, candidate_id: str) -> Candidate | None:
        return self.session.get(Candidate, candidate_id)

    def list_all(self, limit: int = 100, offset: int = 0) -> Sequence[Candidate]:
        return self.session.execute(
            select(Candidate).order_by(Candidate.created_at.desc()).limit(limit).offset(offset)
        ).scalars().all()


# ---------- Evaluation ----------


class EvaluationRepository:
    """Handles evaluation CRUD and status transitions."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create(
        self,
        candidate_id: str,
        job_description_text: str,
        source_file: str | None = None,
        batch_run_id: str | None = None,
    ) -> Evaluation:
        """Creates a new evaluation in RUNNING status."""
        evaluation = Evaluation(
            candidate_id=candidate_id,
            job_description_text=job_description_text,
            job_description_hash=sha256_hex(job_description_text),
            source_file=source_file,
            batch_run_id=batch_run_id,
            status=EvaluationStatus.RUNNING,
            started_at=datetime.now(timezone.utc),
        )
        self.session.add(evaluation)
        self.session.flush()
        return evaluation

    def complete(
        self,
        evaluation_id: str,
        *,
        # Parsing
        raw_text_truncated: bool = False,
        extracted_skills: list[str] | None = None,
        years_experience: float | None = None,
        education: str | None = None,
        verifiable_metrics: list[str] | None = None,
        qdrant_point_id: int | None = None,
        # Retrieval
        cosine_similarity: float | None = None,
        graph_adjacency_score: float | None = None,
        hybrid_score: float | None = None,
        inferred_matches: list[str] | None = None,
        alpha_used: float | None = None,
        # Agent 2
        directly_evidenced: list[str] | None = None,
        inferred_with_confidence: list[dict] | None = None,
        weak_inferences_to_flag: list[str] | None = None,
        # Agent 3
        technical_depth: int | None = None,
        seniority_alignment: int | None = None,
        skill_adjacency_coverage: int | None = None,
        production_readiness: int | None = None,
        rationale: str | None = None,
        # Ranking
        overall_score: float | None = None,
        fitment_level: str | None = None,
        evaluation_score: float | None = None,
        ranking_version: str | None = None,
        # Agent 4
        recruiter_brief: str | None = None,
        # Provenance
        pipeline_version: str | None = None,
        llm_model: str | None = None,
        llm_temperature: float | None = None,
        embedding_model: str | None = None,
        embedding_dim: int | None = None,
        hybrid_alpha: float | None = None,
        skill_graph_nodes: int | None = None,
        skill_graph_edges: int | None = None,
        groq_retry_attempts: int | None = None,
        configuration_snapshot: dict | None = None,
        # Observability
        tokens_used: int | None = None,
        latency_seconds: float | None = None,
        groq_calls: list[dict] | None = None,
    ) -> Evaluation:
        """Marks an evaluation as COMPLETED with all result fields."""
        evaluation = self.session.get(Evaluation, evaluation_id)
        if evaluation is None:
            raise ValueError(f"Evaluation {evaluation_id} not found")

        evaluation.status = EvaluationStatus.COMPLETED
        evaluation.completed_at = datetime.now(timezone.utc)

        # Set all fields
        evaluation.raw_text_truncated = raw_text_truncated
        evaluation.extracted_skills = json.dumps(extracted_skills) if extracted_skills is not None else None
        evaluation.years_experience = years_experience
        evaluation.education = education
        evaluation.verifiable_metrics = json.dumps(verifiable_metrics) if verifiable_metrics is not None else None
        evaluation.qdrant_point_id = qdrant_point_id

        evaluation.cosine_similarity = cosine_similarity
        evaluation.graph_adjacency_score = graph_adjacency_score
        evaluation.hybrid_score = hybrid_score
        evaluation.inferred_matches = json.dumps(inferred_matches) if inferred_matches is not None else None
        evaluation.alpha_used = alpha_used

        evaluation.directly_evidenced = (
            json.dumps(directly_evidenced) if directly_evidenced is not None else None
        )
        evaluation.inferred_with_confidence = (
            json.dumps(inferred_with_confidence) if inferred_with_confidence is not None else None
        )
        evaluation.weak_inferences_to_flag = (
            json.dumps(weak_inferences_to_flag) if weak_inferences_to_flag is not None else None
        )

        evaluation.technical_depth = technical_depth
        evaluation.seniority_alignment = seniority_alignment
        evaluation.skill_adjacency_coverage = skill_adjacency_coverage
        evaluation.production_readiness = production_readiness
        evaluation.rationale = rationale

        evaluation.overall_score = overall_score
        evaluation.fitment_level = fitment_level
        evaluation.evaluation_score = evaluation_score
        evaluation.ranking_version = ranking_version

        evaluation.recruiter_brief = recruiter_brief

        evaluation.pipeline_version = pipeline_version
        evaluation.llm_model = llm_model
        evaluation.llm_temperature = llm_temperature
        evaluation.embedding_model = embedding_model
        evaluation.embedding_dim = embedding_dim
        evaluation.hybrid_alpha = hybrid_alpha
        evaluation.skill_graph_nodes = skill_graph_nodes
        evaluation.skill_graph_edges = skill_graph_edges
        evaluation.groq_retry_attempts = groq_retry_attempts
        evaluation.configuration_snapshot = (
            json.dumps(configuration_snapshot) if configuration_snapshot is not None else None
        )

        evaluation.tokens_used = tokens_used
        evaluation.latency_seconds = latency_seconds
        evaluation.groq_calls = json.dumps(groq_calls) if groq_calls is not None else None

        return evaluation

    def fail(
        self,
        evaluation_id: str,
        *,
        error_type: str,
        error_message: str,
        failed_stage: str,
    ) -> Evaluation:
        """Marks an evaluation as FAILED with error metadata."""
        evaluation = self.session.get(Evaluation, evaluation_id)
        if evaluation is None:
            raise ValueError(f"Evaluation {evaluation_id} not found")

        evaluation.status = EvaluationStatus.FAILED
        evaluation.completed_at = datetime.now(timezone.utc)
        evaluation.error_type = error_type
        evaluation.error_message = error_message
        evaluation.failed_stage = failed_stage

        return evaluation

    def get_by_id(self, evaluation_id: str) -> Evaluation | None:
        return self.session.get(Evaluation, evaluation_id)

    def list_by_candidate(self, candidate_id: str) -> Sequence[Evaluation]:
        return self.session.execute(
            select(Evaluation)
            .where(Evaluation.candidate_id == candidate_id)
            .order_by(Evaluation.created_at.desc())
        ).scalars().all()

    def list_by_status(self, status: EvaluationStatus) -> Sequence[Evaluation]:
        return self.session.execute(
            select(Evaluation).where(Evaluation.status == status)
        ).scalars().all()

    def list_recent(self, limit: int = 50) -> Sequence[Evaluation]:
        """Returns the most recent evaluations, newest first."""
        return self.session.execute(
            select(Evaluation)
            .order_by(Evaluation.created_at.desc())
            .limit(limit)
        ).scalars().all()

    def list_failed(self, limit: int = 50) -> Sequence[Evaluation]:
        """Returns failed evaluations for debugging."""
        return self.session.execute(
            select(Evaluation)
            .where(Evaluation.status == EvaluationStatus.FAILED)
            .order_by(Evaluation.created_at.desc())
            .limit(limit)
        ).scalars().all()

    def count_by_status(self) -> dict[str, int]:
        """Returns evaluation counts grouped by status."""
        from sqlalchemy import func
        results = self.session.execute(
            select(Evaluation.status, func.count(Evaluation.id))
            .group_by(Evaluation.status)
        ).all()
        return {str(status): count for status, count in results}

    def list_by_date_range(
        self, start: datetime, end: datetime, limit: int = 100
    ) -> Sequence[Evaluation]:
        """Returns evaluations within a date range."""
        return self.session.execute(
            select(Evaluation)
            .where(Evaluation.created_at >= start, Evaluation.created_at <= end)
            .order_by(Evaluation.created_at.desc())
            .limit(limit)
        ).scalars().all()

    def list_by_pipeline_version(self, version: str) -> Sequence[Evaluation]:
        """Returns evaluations from a specific pipeline version."""
        return self.session.execute(
            select(Evaluation)
            .where(Evaluation.pipeline_version == version)
            .order_by(Evaluation.created_at.desc())
        ).scalars().all()

    def list_by_ranking_version(self, version: str) -> Sequence[Evaluation]:
        """Returns evaluations from a specific ranking version."""
        return self.session.execute(
            select(Evaluation)
            .where(Evaluation.ranking_version == version)
            .order_by(Evaluation.created_at.desc())
        ).scalars().all()

    def get_candidate_history(self, candidate_id: str) -> Sequence[Evaluation]:
        """Returns all evaluations for a candidate, newest first."""
        return self.session.execute(
            select(Evaluation)
            .where(Evaluation.candidate_id == candidate_id)
            .order_by(Evaluation.created_at.desc())
        ).scalars().all()

    def get_by_source_file(self, source_file: str) -> Sequence[Evaluation]:
        """Returns evaluations for a specific source file."""
        return self.session.execute(
            select(Evaluation)
            .where(Evaluation.source_file == source_file)
            .order_by(Evaluation.created_at.desc())
        ).scalars().all()


# ---------- BatchRun ----------


class BatchRunRepository:
    """Handles batch run lifecycle."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create(
        self,
        job_description_text: str,
        total_candidates: int,
    ) -> BatchRun:
        batch_run = BatchRun(
            job_description_text=job_description_text,
            job_description_hash=sha256_hex(job_description_text),
            total_candidates=total_candidates,
            status=BatchRunStatus.RUNNING,
        )
        self.session.add(batch_run)
        self.session.flush()
        return batch_run

    def increment_completed(self, batch_run_id: str) -> None:
        """Atomically increments completed_count."""
        batch_run = self.session.get(BatchRun, batch_run_id)
        if batch_run is not None:
            batch_run.completed_count += 1

    def increment_failed(self, batch_run_id: str) -> None:
        """Atomically increments failed_count."""
        batch_run = self.session.get(BatchRun, batch_run_id)
        if batch_run is not None:
            batch_run.failed_count += 1

    def complete(self, batch_run_id: str) -> BatchRun:
        """Marks batch as COMPLETED or PARTIAL based on failure count."""
        batch_run = self.session.get(BatchRun, batch_run_id)
        if batch_run is None:
            raise ValueError(f"BatchRun {batch_run_id} not found")

        batch_run.completed_at = datetime.now(timezone.utc)
        if batch_run.failed_count > 0:
            batch_run.status = BatchRunStatus.PARTIAL
        else:
            batch_run.status = BatchRunStatus.COMPLETED
        return batch_run

    def get_by_id(self, batch_run_id: str) -> BatchRun | None:
        return self.session.get(BatchRun, batch_run_id)


# ---------- EvaluationStore (facade) ----------


class EvaluationStore:
    """High-level facade that provides a single entry point for the
    pipeline to persist evaluation results.  Owns all three repositories
    and is designed to be injected into CandidatePipeline via DI.

    Usage:
        store = EvaluationStore(session)
        store.begin_evaluation(candidate_name, resume_hash, jd_text, source_file)
        # ... pipeline runs ...
        store.complete_evaluation(evaluation_id, result)
    """

    def __init__(self, session: Session) -> None:
        self.session = session
        self.candidates = CandidateRepository(session)
        self.evaluations = EvaluationRepository(session)
        self.batch_runs = BatchRunRepository(session)

    def begin_evaluation(
        self,
        candidate_name: str,
        resume_hash: str,
        job_description_text: str,
        source_file: str | None = None,
        batch_run_id: str | None = None,
    ) -> tuple[Candidate, Evaluation]:
        """Creates or retrieves the candidate and starts a new evaluation.

        Returns (candidate, evaluation) — the evaluation is in RUNNING
        status and must be completed or failed by the caller.
        """
        candidate = self.candidates.get_or_create(candidate_name, resume_hash)
        evaluation = self.evaluations.create(
            candidate_id=candidate.id,
            job_description_text=job_description_text,
            source_file=source_file,
            batch_run_id=batch_run_id,
        )
        self.session.flush()
        return candidate, evaluation

    def complete_evaluation(
        self,
        evaluation_id: str,
        result,  # CandidateEvaluationResult from pipeline.py
        *,
        qdrant_point_id: int | None = None,
        provenance: dict | None = None,
    ) -> None:
        """Persists a successful CandidateEvaluationResult."""
        self.evaluations.complete(
            evaluation_id,
            raw_text_truncated=result.raw_text_truncated,
            extracted_skills=result.candidate.skills,
            years_experience=result.candidate.years_experience,
            education=result.candidate.education,
            verifiable_metrics=result.candidate.verifiable_metrics,
            qdrant_point_id=qdrant_point_id,
            cosine_similarity=result.hybrid_score.cosine_similarity,
            graph_adjacency_score=result.hybrid_score.graph_adjacency_score,
            hybrid_score=result.hybrid_score.hybrid_score,
            inferred_matches=result.hybrid_score.inferred_matches,
            alpha_used=provenance.get("hybrid_alpha") if provenance else None,
            directly_evidenced=result.verification.directly_evidenced,
            inferred_with_confidence=[s.model_dump() for s in result.verification.inferred_with_confidence],
            weak_inferences_to_flag=result.verification.weak_inferences_to_flag,
            technical_depth=result.gaps.technical_depth,
            seniority_alignment=result.gaps.seniority_alignment,
            skill_adjacency_coverage=result.gaps.skill_adjacency_coverage,
            production_readiness=result.gaps.production_readiness,
            rationale=result.gaps.rationale,
            overall_score=result.overall_score,
            fitment_level=result.fitment_level,
            evaluation_score=result.evaluation_score,
            ranking_version=result.ranking_version,
            recruiter_brief=result.recruiter_brief,
            pipeline_version=provenance.get("pipeline_version") if provenance else None,
            llm_model=provenance.get("llm_model") if provenance else None,
            llm_temperature=provenance.get("llm_temperature") if provenance else None,
            embedding_model=provenance.get("embedding_model") if provenance else None,
            embedding_dim=provenance.get("embedding_dim") if provenance else None,
            hybrid_alpha=provenance.get("hybrid_alpha") if provenance else None,
            skill_graph_nodes=provenance.get("skill_graph_nodes") if provenance else None,
            skill_graph_edges=provenance.get("skill_graph_edges") if provenance else None,
            groq_retry_attempts=provenance.get("groq_retry_attempts") if provenance else None,
            configuration_snapshot=provenance.get("configuration_snapshot") if provenance else None,
            tokens_used=result.tokens_used,
            latency_seconds=result.latency_seconds,
            groq_calls=None,  # observability records are ephemeral; only totals persisted
        )
        self.session.flush()

    def fail_evaluation(
        self,
        evaluation_id: str,
        exc: Exception,
        failed_stage: str,
    ) -> None:
        """Persists a failed evaluation with error metadata."""
        self.evaluations.fail(
            evaluation_id,
            error_type=type(exc).__name__,
            error_message=str(exc)[:2000],  # cap to avoid DB bloat from huge tracebacks
            failed_stage=failed_stage,
        )
        self.session.flush()
