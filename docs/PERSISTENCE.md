# TalentGraph AI — Persistence

## Overview

P3 introduced durable evaluation persistence via SQLAlchemy, enabling:
- Historical score comparison
- Reproducibility audits
- Batch-run tracking
- Candidate deduplication

## Architecture

```
CandidatePipeline
       │
       ├── begin_evaluation()    → Candidate + Evaluation (RUNNING)
       │
       ├── [evaluation runs]
       │
       ├── complete_evaluation() → Evaluation (COMPLETED)
       │
       └── fail_evaluation()     → Evaluation (FAILED, error metadata)
```

## Entity Model

```
Candidate
   │
   ├── name, resume_hash (dedup key)
   │
   └──< Evaluation
             │
             ├── status: RUNNING | COMPLETED | FAILED
             ├── job_description_text, job_description_hash
             ├── [parsing results]
             ├── [retrieval signals]
             ├── [Agent 2 verification]
             ├── [Agent 3 gap evaluation]
             ├── [Agent 4 recruiter brief]
             ├── [ranking result]
             ├── [provenance metadata]
             ├── [observability data]
             └── [error tracking]
```

## Deduplication

Same resume text (same SHA-256 hash) → same `candidate_id`. Re-uploading
the same resume creates a new `Evaluation` linked to the same `Candidate`.

## Thread Safety

- SQLite WAL mode for concurrent reads
- `check_same_thread=False` for ThreadPoolExecutor batch workers
- Write serialization via SQLite's built-in locking

## Configuration

```bash
# SQLite (default)
DATABASE_URL=sqlite:///./talentgraph.db

# PostgreSQL (production)
DATABASE_URL=postgresql://user:pass@host/dbname
```

## Migrations

Alembic manages schema migrations:
```bash
alembic upgrade head    # apply migrations
alembic downgrade -1    # rollback one migration
```

Migrations run automatically on Docker startup.
