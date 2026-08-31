"""Unit and integration tests for the P3 persistence layer.

Validates ORM model creation, repository CRUD, candidate deduplication,
evaluation lifecycle (RUNNING → COMPLETED/FAILED), provenance metadata,
and architectural boundaries.
"""

from __future__ import annotations

import json
import os
import sys
import threading

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.persistence.database import Base
from src.persistence.models import (
    BatchRunStatus,
    Candidate,
    Evaluation,
    EvaluationStatus,
)
from src.persistence.repositories import (
    BatchRunRepository,
    CandidateRepository,
    EvaluationRepository,
    EvaluationStore,
    sha256_hex,
)

# ---------- Fixtures ----------


@pytest.fixture()
def db_session():
    """Creates an isolated in-memory SQLite database for each test."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestSession = sessionmaker(bind=engine, class_=Session)
    session = TestSession()
    try:
        yield session
        session.rollback()
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def candidates(db_session):
    return CandidateRepository(db_session)


@pytest.fixture()
def evaluations(db_session):
    return EvaluationRepository(db_session)


@pytest.fixture()
def batch_runs(db_session):
    return BatchRunRepository(db_session)


@pytest.fixture()
def store(db_session):
    return EvaluationStore(db_session)


# ---------- sha256_hex ----------


class TestSha256Hex:
    def test_deterministic(self):
        assert sha256_hex("hello") == sha256_hex("hello")

    def test_different_inputs_differ(self):
        assert sha256_hex("hello") != sha256_hex("world")

    def test_empty_string(self):
        h = sha256_hex("")
        assert len(h) == 64  # SHA-256 hex digest


# ---------- Candidate Repository ----------


class TestCandidateRepository:
    def test_create_candidate(self, candidates, db_session):
        c = candidates.get_or_create("Jordan Ellis", sha256_hex("resume text"))
        db_session.flush()
        assert c.id is not None
        assert c.name == "Jordan Ellis"
        assert c.resume_hash == sha256_hex("resume text")

    def test_deduplication_by_hash(self, candidates, db_session):
        c1 = candidates.get_or_create("Jordan Ellis", sha256_hex("same text"))
        db_session.flush()
        c2 = candidates.get_or_create("Jordan Ellis", sha256_hex("same text"))
        db_session.flush()
        assert c1.id == c2.id  # same hash → same candidate

    def test_different_hash_creates_new_candidate(self, candidates, db_session):
        c1 = candidates.get_or_create("Jordan Ellis", sha256_hex("text A"))
        db_session.flush()
        c2 = candidates.get_or_create("Jordan Ellis", sha256_hex("text B"))
        db_session.flush()
        assert c1.id != c2.id

    def test_name_update_on_reupload(self, candidates, db_session):
        c1 = candidates.get_or_create("Jordan Ellis", sha256_hex("text"))
        db_session.flush()
        c2 = candidates.get_or_create("Jordan Ellis II", sha256_hex("text"))
        db_session.flush()
        assert c1.id == c2.id
        assert c2.name == "Jordan Ellis II"  # name updated

    def test_get_by_id(self, candidates, db_session):
        c = candidates.get_or_create("Test", sha256_hex("text"))
        db_session.flush()
        found = candidates.get_by_id(c.id)
        assert found is not None
        assert found.name == "Test"

    def test_list_all(self, candidates, db_session):
        candidates.get_or_create("A", sha256_hex("a"))
        candidates.get_or_create("B", sha256_hex("b"))
        db_session.flush()
        all_c = candidates.list_all()
        assert len(all_c) == 2


# ---------- Evaluation Repository ----------


class TestEvaluationRepository:
    def test_create_evaluation(self, evaluations, candidates, db_session):
        c = candidates.get_or_create("Test", sha256_hex("text"))
        db_session.flush()
        e = evaluations.create(
            candidate_id=c.id,
            job_description_text="Looking for Python dev",
            source_file="test.pdf",
        )
        db_session.flush()
        assert e.id is not None
        assert e.status == EvaluationStatus.RUNNING
        assert e.candidate_id == c.id
        assert e.job_description_hash == sha256_hex("Looking for Python dev")

    def test_complete_evaluation(self, evaluations, candidates, db_session):
        c = candidates.get_or_create("Test", sha256_hex("text"))
        db_session.flush()
        e = evaluations.create(candidate_id=c.id, job_description_text="JD text")
        db_session.flush()
        evaluations.complete(
            e.id,
            overall_score=75.0,
            fitment_level="Moderate Match",
            technical_depth=80,
            seniority_alignment=70,
            skill_adjacency_coverage=90,
            production_readiness=60,
            extracted_skills=["Python", "Docker"],
            recruiter_brief="Strong candidate.",
            tokens_used=500,
            latency_seconds=2.5,
            pipeline_version="3.0.0",
            llm_model="llama-3.3-70b-versatile",
        )
        db_session.flush()
        updated = evaluations.get_by_id(e.id)
        assert updated.status == EvaluationStatus.COMPLETED
        assert updated.overall_score == 75.0
        assert updated.fitment_level == "Moderate Match"
        assert updated.technical_depth == 80
        assert updated.recruiter_brief == "Strong candidate."
        assert updated.tokens_used == 500
        assert updated.completed_at is not None

    def test_fail_evaluation(self, evaluations, candidates, db_session):
        c = candidates.get_or_create("Test", sha256_hex("text"))
        db_session.flush()
        e = evaluations.create(candidate_id=c.id, job_description_text="JD text")
        db_session.flush()
        evaluations.fail(
            e.id,
            error_type="ParsingError",
            error_message="Could not open PDF file",
            failed_stage="parse_resume",
        )
        db_session.flush()
        updated = evaluations.get_by_id(e.id)
        assert updated.status == EvaluationStatus.FAILED
        assert updated.error_type == "ParsingError"
        assert updated.error_message == "Could not open PDF file"
        assert updated.failed_stage == "parse_resume"
        assert updated.completed_at is not None

    def test_json_fields_roundtrip(self, evaluations, candidates, db_session):
        c = candidates.get_or_create("Test", sha256_hex("text"))
        db_session.flush()
        e = evaluations.create(candidate_id=c.id, job_description_text="JD text")
        db_session.flush()
        evaluations.complete(
            e.id,
            extracted_skills=["Python", "crewAI"],
            inferred_matches=["crewAI -> LangChain"],
            directly_evidenced=["Python"],
            inferred_with_confidence=[{"skill": "LangChain", "confidence": "high", "reason": "adjacent"}],
            weak_inferences_to_flag=["Kubernetes"],
            configuration_snapshot={"groq_model": "test", "temperature": 0.0},
        )
        db_session.flush()
        updated = evaluations.get_by_id(e.id)
        assert json.loads(updated.extracted_skills) == ["Python", "crewAI"]
        assert json.loads(updated.inferred_matches) == ["crewAI -> LangChain"]
        assert json.loads(updated.directly_evidenced) == ["Python"]
        inf = json.loads(updated.inferred_with_confidence)
        assert inf[0]["skill"] == "LangChain"
        assert json.loads(updated.weak_inferences_to_flag) == ["Kubernetes"]
        snap = json.loads(updated.configuration_snapshot)
        assert snap["groq_model"] == "test"

    def test_list_by_candidate(self, evaluations, candidates, db_session):
        c = candidates.get_or_create("Test", sha256_hex("text"))
        db_session.flush()
        evaluations.create(candidate_id=c.id, job_description_text="JD 1")
        evaluations.create(candidate_id=c.id, job_description_text="JD 2")
        db_session.flush()
        result = evaluations.list_by_candidate(c.id)
        assert len(result) == 2

    def test_list_by_status(self, evaluations, candidates, db_session):
        c = candidates.get_or_create("Test", sha256_hex("text"))
        db_session.flush()
        e1 = evaluations.create(candidate_id=c.id, job_description_text="JD 1")
        evaluations.create(candidate_id=c.id, job_description_text="JD 2")
        db_session.flush()
        evaluations.complete(e1.id, overall_score=80.0, fitment_level="High Match")
        db_session.flush()
        running = evaluations.list_by_status(EvaluationStatus.RUNNING)
        completed = evaluations.list_by_status(EvaluationStatus.COMPLETED)
        assert len(running) == 1
        assert len(completed) == 1


# ---------- BatchRun Repository ----------


class TestBatchRunRepository:
    def test_create_batch_run(self, batch_runs, db_session):
        b = batch_runs.create("JD text", total_candidates=3)
        db_session.flush()
        assert b.id is not None
        assert b.status == BatchRunStatus.RUNNING
        assert b.total_candidates == 3
        assert b.completed_count == 0
        assert b.failed_count == 0

    def test_increment_counters(self, batch_runs, db_session):
        b = batch_runs.create("JD text", total_candidates=3)
        db_session.flush()
        batch_runs.increment_completed(b.id)
        batch_runs.increment_completed(b.id)
        batch_runs.increment_failed(b.id)
        db_session.flush()
        updated = batch_runs.get_by_id(b.id)
        assert updated.completed_count == 2
        assert updated.failed_count == 1

    def test_complete_with_no_failures(self, batch_runs, db_session):
        b = batch_runs.create("JD text", total_candidates=2)
        db_session.flush()
        batch_runs.increment_completed(b.id)
        batch_runs.increment_completed(b.id)
        batch_runs.complete(b.id)
        db_session.flush()
        updated = batch_runs.get_by_id(b.id)
        assert updated.status == BatchRunStatus.COMPLETED
        assert updated.completed_at is not None

    def test_complete_with_failures(self, batch_runs, db_session):
        b = batch_runs.create("JD text", total_candidates=3)
        db_session.flush()
        batch_runs.increment_completed(b.id)
        batch_runs.increment_failed(b.id)
        batch_runs.complete(b.id)
        db_session.flush()
        updated = batch_runs.get_by_id(b.id)
        assert updated.status == BatchRunStatus.PARTIAL


# ---------- EvaluationStore (facade) ----------


class TestEvaluationStoreFacade:
    def test_begin_and_complete(self, store, db_session):
        _candidate, evaluation = store.begin_evaluation(
            candidate_name="Jordan Ellis",
            resume_hash=sha256_hex("resume text"),
            job_description_text="Looking for Python dev",
            source_file="test.pdf",
        )
        db_session.flush()
        assert evaluation.status == EvaluationStatus.RUNNING

        # Simulate a result
        from src.pipeline import CandidateEvaluationResult
        from src.schemas import (
            ExtractedResume,
            GapEvaluation,
            HybridScore,
            SkillVerificationResult,
        )

        result = CandidateEvaluationResult(
            candidate=ExtractedResume(
                candidate_name="Jordan Ellis",
                skills=["Python", "Docker"],
                years_experience=4.0,
                education="B.Tech CS",
            ),
            hybrid_score=HybridScore(
                cosine_similarity=0.8,
                graph_adjacency_score=0.7,
                hybrid_score=0.75,
            ),
            verification=SkillVerificationResult(
                directly_evidenced=["Python"],
            ),
            gaps=GapEvaluation(
                technical_depth=80,
                seniority_alignment=70,
                skill_adjacency_coverage=90,
                production_readiness=60,
                rationale="test",
            ),
            recruiter_brief="Strong candidate.",
            overall_score=75.0,
            fitment_level="Moderate Match",
            tokens_used=500,
            latency_seconds=2.5,
            source_file="test.pdf",
            ranking_version="1.0.0",
        )

        store.complete_evaluation(
            evaluation.id, result,
            qdrant_point_id=42,
            provenance={
                "pipeline_version": "3.0.0",
                "llm_model": "llama-3.3-70b-versatile",
                "hybrid_alpha": 0.0,
                "embedding_model": "all-MiniLM-L6-v2",
                "embedding_dim": 384,
                "skill_graph_nodes": 46,
                "skill_graph_edges": 52,
            },
        )
        db_session.flush()

        updated = store.evaluations.get_by_id(evaluation.id)
        assert updated.status == EvaluationStatus.COMPLETED
        assert updated.overall_score == 75.0
        assert updated.qdrant_point_id == 42
        assert updated.pipeline_version == "3.0.0"
        assert updated.llm_model == "llama-3.3-70b-versatile"

    def test_begin_and_fail(self, store, db_session):
        _candidate, evaluation = store.begin_evaluation(
            candidate_name="Test",
            resume_hash=sha256_hex("text"),
            job_description_text="JD",
        )
        db_session.flush()

        store.fail_evaluation(
            evaluation.id,
            exc=ValueError("Could not open PDF"),
            failed_stage="parse_resume",
        )
        db_session.flush()

        updated = store.evaluations.get_by_id(evaluation.id)
        assert updated.status == EvaluationStatus.FAILED
        assert updated.error_type == "ValueError"
        assert updated.failed_stage == "parse_resume"

    def test_candidate_deduplication_across_evaluations(self, store, db_session):
        c1, e1 = store.begin_evaluation(
            candidate_name="Jordan Ellis",
            resume_hash=sha256_hex("same resume"),
            job_description_text="JD 1",
        )
        db_session.flush()
        c2, e2 = store.begin_evaluation(
            candidate_name="Jordan Ellis",
            resume_hash=sha256_hex("same resume"),
            job_description_text="JD 2",
        )
        db_session.flush()
        assert c1.id == c2.id  # same resume → same candidate
        assert e1.id != e2.id  # different evaluations


# ---------- Provenance ----------


class TestProvenance:
    def test_provenance_collected(self):
        from src.pipeline import _collect_provenance

        p = _collect_provenance()
        assert "pipeline_version" in p
        assert "ranking_version" in p
        assert "llm_model" in p
        assert "embedding_model" in p
        assert "hybrid_alpha" in p
        assert "skill_graph_nodes" in p
        assert "skill_graph_edges" in p
        assert "configuration_snapshot" in p
        # API key must NOT be in provenance
        assert "groq_api_key" not in p.get("configuration_snapshot", {})


# ---------- Architecture ----------


class TestArchitecture:
    def test_persistence_does_not_import_gradio(self):
        import src.persistence.database as db_mod
        import src.persistence.models as models_mod
        import src.persistence.repositories as repos_mod

        assert "gradio" not in db_mod.__dict__
        assert "gradio" not in models_mod.__dict__
        assert "gradio" not in repos_mod.__dict__

    def test_persistence_does_not_import_ui(self):
        """None of the persistence modules should import from src.ui."""
        import src.persistence.database as db_mod
        import src.persistence.models as models_mod
        import src.persistence.repositories as repos_mod

        # Module-level dunder and stdlib names that incidentally contain "ui"
        _SKIP = {"__builtins__", "__name__", "__doc__", "__package__",
                 "__loader__", "__spec__", "__file__",
                 "uuid", "_uuid", "Mutex"}
        for mod in (db_mod, models_mod, repos_mod):
            for key in mod.__dict__:
                if key in _SKIP:
                    continue
                if "ui" in key.lower():
                    raise AssertionError(f"{mod.__name__} references ui: {key}")


# ---------- Concurrency ----------


class TestPersistenceConcurrency:
    def test_concurrent_candidate_deduplication(self, tmp_path):
        """Two threads creating the same candidate must not produce duplicates.

        Uses a file-based SQLite in a temp dir so each thread gets its own
        Session with check_same_thread=False, and concurrent writes are
        serialized by SQLite's WAL mode.
        """
        db_path = tmp_path / "concurrent_test.db"
        engine = create_engine(
            f"sqlite:///{db_path}",
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(engine)
        TestSession = sessionmaker(bind=engine, class_=Session)

        errors = []

        def worker():
            try:
                session = TestSession()
                repo = CandidateRepository(session)
                repo.get_or_create("Jordan Ellis", sha256_hex("same resume"))
                session.commit()
                session.close()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == [], f"Concurrent dedup errors: {errors}"

        session = TestSession()
        count = session.query(Candidate).count()
        session.close()
        engine.dispose()
        assert count == 1, f"Expected 1 candidate, got {count}"

    def test_concurrent_evaluations_for_same_candidate(self, tmp_path):
        """Multiple evaluations for the same candidate must not conflict."""
        db_path = tmp_path / "concurrent_eval_test.db"
        engine = create_engine(
            f"sqlite:///{db_path}",
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(engine)
        TestSession = sessionmaker(bind=engine, class_=Session)

        errors = []
        N = 5

        def worker(i):
            try:
                s = TestSession()
                st = EvaluationStore(s)
                st.begin_evaluation(
                    "Test", sha256_hex("text"), f"JD {i}",
                )
                s.commit()
                s.close()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == [], f"Concurrent eval errors: {errors}"

        session = TestSession()
        eval_count = session.query(Evaluation).count()
        session.close()
        engine.dispose()
        assert eval_count == N, f"Expected {N} evaluations, got {eval_count}"


# ---------- Failure never reports COMPLETED ----------


class TestFailureSemantics:
    def test_failed_evaluation_never_reports_completed(self, store, db_session):
        """A FAILED evaluation must have status=FAILED, not COMPLETED."""
        _candidate, evaluation = store.begin_evaluation(
            candidate_name="Test",
            resume_hash=sha256_hex("text"),
            job_description_text="JD",
        )
        db_session.flush()

        store.fail_evaluation(
            evaluation.id,
            exc=RuntimeError("embedder download failed"),
            failed_stage="compute_hybrid_score",
        )
        db_session.flush()

        updated = store.evaluations.get_by_id(evaluation.id)
        assert updated.status == EvaluationStatus.FAILED
        assert updated.completed_at is not None  # timestamped even on failure
        assert updated.overall_score is None  # no fabricated score
        assert updated.fitment_level is None  # no fabricated fitment
