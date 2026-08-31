"""SQLAlchemy ORM models for evaluation persistence.

Entities:
- Candidate: Stable identity for a resume (deduplicated by content hash)
- Evaluation: One evaluation run of a candidate against a job description
- BatchRun: Groups multiple evaluations from a single batch submission
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid.uuid4())


# ---------- Enums ----------

class EvaluationStatus(str, enum.Enum):
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class BatchRunStatus(str, enum.Enum):
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"  # some candidates succeeded, some failed


# ---------- Candidate ----------

class Candidate(Base):
    """Stable identity for a resume.  Deduplicated by content hash —
    re-uploading the same resume creates a new Evaluation, not a new
    Candidate.
    """
    __tablename__ = "candidates"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    resume_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    # Relationship
    evaluations: Mapped[list[Evaluation]] = relationship(
        "Evaluation", back_populates="candidate", cascade="all, delete-orphan"
    )


# ---------- Evaluation ----------

class Evaluation(Base):
    """One evaluation run: candidate + job description → scores + agents."""
    __tablename__ = "evaluations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    candidate_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("candidates.id"), nullable=False, index=True
    )
    batch_run_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("batch_runs.id"), nullable=True, index=True
    )
    status: Mapped[EvaluationStatus] = mapped_column(
        Enum(EvaluationStatus), nullable=False, default=EvaluationStatus.RUNNING
    )

    # Job description
    job_description_text: Mapped[str] = mapped_column(Text, nullable=False)
    job_description_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)

    # --- Parsing results (Agent 1 output) ---
    source_file: Mapped[str | None] = mapped_column(String(512), nullable=True)
    raw_text_truncated: Mapped[bool] = mapped_column(Boolean, default=False)
    extracted_skills: Mapped[str | None] = mapped_column(Text, nullable=True)  # JSON list[str]
    years_experience: Mapped[float | None] = mapped_column(Float, nullable=True)
    education: Mapped[str | None] = mapped_column(String(512), nullable=True)
    verifiable_metrics: Mapped[str | None] = mapped_column(Text, nullable=True)  # JSON list[str]
    qdrant_point_id: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # --- Retrieval signals (deterministic) ---
    cosine_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    graph_adjacency_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    hybrid_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    inferred_matches: Mapped[str | None] = mapped_column(Text, nullable=True)  # JSON list[str]
    alpha_used: Mapped[float | None] = mapped_column(Float, nullable=True)

    # --- Skill verification (Agent 2, LLM-generated) ---
    directly_evidenced: Mapped[str | None] = mapped_column(Text, nullable=True)  # JSON list[str]
    inferred_with_confidence: Mapped[str | None] = mapped_column(Text, nullable=True)  # JSON list
    weak_inferences_to_flag: Mapped[str | None] = mapped_column(Text, nullable=True)  # JSON list[str]

    # --- Gap evaluation (Agent 3, LLM-generated) ---
    technical_depth: Mapped[int | None] = mapped_column(Integer, nullable=True)
    seniority_alignment: Mapped[int | None] = mapped_column(Integer, nullable=True)
    skill_adjacency_coverage: Mapped[int | None] = mapped_column(Integer, nullable=True)
    production_readiness: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)

    # --- Ranking (deterministic) ---
    overall_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    fitment_level: Mapped[str | None] = mapped_column(String(32), nullable=True)
    evaluation_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    ranking_version: Mapped[str | None] = mapped_column(String(32), nullable=True)

    # --- Recruiter brief (Agent 4, LLM-generated) ---
    recruiter_brief: Mapped[str | None] = mapped_column(Text, nullable=True)

    # --- Provenance / reproducibility ---
    pipeline_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    llm_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    llm_temperature: Mapped[float | None] = mapped_column(Float, nullable=True)
    embedding_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    embedding_dim: Mapped[int | None] = mapped_column(Integer, nullable=True)
    hybrid_alpha: Mapped[float | None] = mapped_column(Float, nullable=True)
    skill_graph_nodes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    skill_graph_edges: Mapped[int | None] = mapped_column(Integer, nullable=True)
    groq_retry_attempts: Mapped[int | None] = mapped_column(Integer, nullable=True)
    configuration_snapshot: Mapped[str | None] = mapped_column(Text, nullable=True)  # JSON

    # --- Observability ---
    tokens_used: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latency_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    groq_calls: Mapped[str | None] = mapped_column(Text, nullable=True)  # JSON list[GroqCallRecord]

    # --- Error tracking ---
    error_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    failed_stage: Mapped[str | None] = mapped_column(String(128), nullable=True)

    # --- Timestamps ---
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    # Relationship
    candidate: Mapped[Candidate] = relationship("Candidate", back_populates="evaluations")
    batch_run: Mapped[BatchRun | None] = relationship("BatchRun", back_populates="evaluations")


# ---------- BatchRun ----------

class BatchRun(Base):
    """Groups multiple evaluations from a single batch submission."""
    __tablename__ = "batch_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    job_description_text: Mapped[str] = mapped_column(Text, nullable=False)
    job_description_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[BatchRunStatus] = mapped_column(
        Enum(BatchRunStatus), nullable=False, default=BatchRunStatus.RUNNING
    )
    total_candidates: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completed_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    # Relationship
    evaluations: Mapped[list[Evaluation]] = relationship(
        "Evaluation", back_populates="batch_run", cascade="all, delete-orphan"
    )
