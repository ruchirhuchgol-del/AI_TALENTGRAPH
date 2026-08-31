"""FastAPI application for TalentGraph AI (P6).

Provides a thin REST API that delegates to CandidatePipeline.
Contains NO business logic — only HTTP translation.

Endpoints:
    POST /evaluations — evaluate a candidate (auth required)
    GET  /evaluations/{id} — retrieve evaluation (auth required)
    GET  /candidates/{id}/history — history (auth required)
    GET  /health — liveness (public)
    GET  /ready — readiness (public)
    GET  /metrics — session observability (auth required)
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import uuid
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile

from ..health import liveness, readiness
from ..pipeline import CandidateEvaluationResult, CandidatePipeline
from .auth import verify_api_key

app = FastAPI(
    title="TalentGraph AI",
    description="Explainable AI Candidate Evaluation & Ranking Platform",
    version="6.0.0",
)

# --- P6.2: Wire persistence into the default pipeline ---
_default_evaluation_store = None
try:
    from ..persistence.database import get_session_factory, init_db
    init_db()
    _session_factory = get_session_factory()
    _db_session = _session_factory()
    from ..persistence.repositories import EvaluationStore
    _default_evaluation_store = EvaluationStore(_db_session)
except Exception:  # noqa: BLE001 — persistence optional at startup
    _default_evaluation_store = None

_default_pipeline = CandidatePipeline(evaluation_store=_default_evaluation_store)

# --- P6.3: Input validation constants ---
MAX_RESUME_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".pdf", ".docx"}
MAX_JD_LENGTH = 10_000
MIN_JD_LENGTH = 10
MAX_FILENAME_LENGTH = 255


def _validate_resume(filename: str | None, size: int) -> str:
    """Validates uploaded resume file. Returns sanitized suffix."""
    if not filename:
        raise HTTPException(status_code=422, detail="Resume filename is required")

    if len(filename) > MAX_FILENAME_LENGTH:
        raise HTTPException(status_code=422, detail="Filename too long")

    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    if size > MAX_RESUME_SIZE_BYTES:
        max_mb = MAX_RESUME_SIZE_BYTES // (1024 * 1024)
        raise HTTPException(status_code=422, detail=f"Resume too large. Maximum: {max_mb} MB")

    return ext or ".pdf"


def _validate_job_description(jd: str) -> str:
    """Validates job description input."""
    jd = jd.strip()
    if len(jd) < MIN_JD_LENGTH:
        raise HTTPException(
            status_code=422,
            detail=f"Job description too short. Minimum: {MIN_JD_LENGTH} characters",
        )
    if len(jd) > MAX_JD_LENGTH:
        raise HTTPException(
            status_code=422,
            detail=f"Job description too long. Maximum: {MAX_JD_LENGTH} characters",
        )
    return jd


# --- Public endpoints (no auth) ---


@app.get("/health")
def health_endpoint() -> dict[str, Any]:
    """Liveness probe — always returns 200 if process is alive."""
    return {"status": "ok", "alive": liveness()}


@app.get("/ready")
def readiness_endpoint() -> dict[str, Any]:
    """Readiness probe — checks config, database, Qdrant."""
    result = readiness()
    if not result["ready"]:
        raise HTTPException(status_code=503, detail=result)
    return result


# --- Authenticated endpoints ---


@app.get("/metrics")
def metrics_endpoint(
    _auth: str | None = Depends(verify_api_key),
) -> dict[str, Any]:
    """Session observability summary."""
    from ..observability import session_summary
    return session_summary()


@app.post("/evaluations", response_model=CandidateEvaluationResult)
async def create_evaluation(
    resume: UploadFile = File(...),  # noqa: B008
    job_description: str = Form(...),
    target_skills: str = Form(default=""),
    _auth: str | None = Depends(verify_api_key),
) -> CandidateEvaluationResult:
    """Evaluate a single candidate resume against a job description."""
    # Read content first to validate size before writing to disk
    content = await resume.read()
    _validate_resume(resume.filename, len(content))
    validated_jd = _validate_job_description(job_description)

    suffix = os.path.splitext(resume.filename or "resume.pdf")[1] or ".pdf"
    tmp_path = os.path.join(tempfile.gettempdir(), f"tg_{uuid.uuid4().hex}{suffix}")
    try:
        with open(tmp_path, "wb") as f:
            f.write(content)

        skills = [s.strip() for s in target_skills.split(",") if s.strip()] or None
        result = _default_pipeline.evaluate(
            tmp_path,
            validated_jd,
            target_skills=skills,
            include_similar_candidates=False,
        )
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)


@app.get("/evaluations/{evaluation_id}")
def get_evaluation(
    evaluation_id: str,
    _auth: str | None = Depends(verify_api_key),
) -> dict[str, Any]:
    """Retrieve a persisted evaluation by ID."""
    try:
        from ..persistence.database import get_session_factory
        from ..persistence.models import Evaluation
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="Persistence not available") from exc

    factory = get_session_factory()
    session = factory()
    try:
        evaluation = session.get(Evaluation, evaluation_id)
        if evaluation is None:
            raise HTTPException(status_code=404, detail="Evaluation not found")
        return {
            "id": evaluation.id,
            "candidate_id": evaluation.candidate_id,
            "status": evaluation.status.value if evaluation.status else None,
            "overall_score": evaluation.overall_score,
            "fitment_level": evaluation.fitment_level,
            "source_file": evaluation.source_file,
            "pipeline_version": evaluation.pipeline_version,
            "ranking_version": evaluation.ranking_version,
            "tokens_used": evaluation.tokens_used,
            "latency_seconds": evaluation.latency_seconds,
            "started_at": evaluation.started_at.isoformat() if evaluation.started_at else None,
            "completed_at": evaluation.completed_at.isoformat() if evaluation.completed_at else None,
            "error_type": evaluation.error_type,
            "failed_stage": evaluation.failed_stage,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Database not initialized") from exc
    finally:
        session.close()


@app.get("/candidates/{candidate_id}/history")
def get_candidate_history(
    candidate_id: str,
    _auth: str | None = Depends(verify_api_key),
) -> list[dict[str, Any]]:
    """Retrieve evaluation history for a candidate."""
    try:
        from ..persistence.database import get_session_factory
        from ..persistence.repositories import EvaluationRepository
    except ImportError:
        return []

    factory = get_session_factory()
    session = factory()
    try:
        repo = EvaluationRepository(session)
        evaluations = repo.get_candidate_history(candidate_id)
        return [
            {
                "id": e.id,
                "status": e.status.value if e.status else None,
                "overall_score": e.overall_score,
                "fitment_level": e.fitment_level,
                "ranking_version": e.ranking_version,
                "pipeline_version": e.pipeline_version,
                "created_at": e.created_at.isoformat() if e.created_at else None,
            }
            for e in evaluations
        ]
    except Exception:  # noqa: BLE001
        return []
    finally:
        session.close()
