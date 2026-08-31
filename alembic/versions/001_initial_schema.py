"""Initial schema: candidates, evaluations, batch_runs

Revision ID: 001
Revises:
Create Date: 2026-08-30
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # --- candidates ---
    op.create_table(
        "candidates",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("resume_hash", sa.String(64), unique=True, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    # --- batch_runs ---
    op.create_table(
        "batch_runs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("job_description_text", sa.Text, nullable=False),
        sa.Column("job_description_hash", sa.String(64), nullable=False),
        sa.Column(
            "status",
            sa.Enum("RUNNING", "COMPLETED", "PARTIAL", name="batchrunstatus"),
            nullable=False,
            server_default="RUNNING",
        ),
        sa.Column("total_candidates", sa.Integer, nullable=False, server_default="0"),
        sa.Column("completed_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("failed_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    # --- evaluations ---
    op.create_table(
        "evaluations",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "candidate_id",
            sa.String(36),
            sa.ForeignKey("candidates.id"),
            nullable=False,
        ),
        sa.Column(
            "batch_run_id",
            sa.String(36),
            sa.ForeignKey("batch_runs.id"),
            nullable=True,
        ),
        sa.Column(
            "status",
            sa.Enum("RUNNING", "COMPLETED", "FAILED", name="evaluationstatus"),
            nullable=False,
            server_default="RUNNING",
        ),
        # Job description
        sa.Column("job_description_text", sa.Text, nullable=False),
        sa.Column("job_description_hash", sa.String(64), nullable=False),
        # Parsing
        sa.Column("source_file", sa.String(512), nullable=True),
        sa.Column("raw_text_truncated", sa.Boolean, server_default="0"),
        sa.Column("extracted_skills", sa.Text, nullable=True),
        sa.Column("years_experience", sa.Float, nullable=True),
        sa.Column("education", sa.String(512), nullable=True),
        sa.Column("verifiable_metrics", sa.Text, nullable=True),
        sa.Column("qdrant_point_id", sa.Integer, nullable=True),
        # Retrieval signals
        sa.Column("cosine_similarity", sa.Float, nullable=True),
        sa.Column("graph_adjacency_score", sa.Float, nullable=True),
        sa.Column("hybrid_score", sa.Float, nullable=True),
        sa.Column("inferred_matches", sa.Text, nullable=True),
        sa.Column("alpha_used", sa.Float, nullable=True),
        # Skill verification (Agent 2)
        sa.Column("directly_evidenced", sa.Text, nullable=True),
        sa.Column("inferred_with_confidence", sa.Text, nullable=True),
        sa.Column("weak_inferences_to_flag", sa.Text, nullable=True),
        # Gap evaluation (Agent 3)
        sa.Column("technical_depth", sa.Integer, nullable=True),
        sa.Column("seniority_alignment", sa.Integer, nullable=True),
        sa.Column("skill_adjacency_coverage", sa.Integer, nullable=True),
        sa.Column("production_readiness", sa.Integer, nullable=True),
        sa.Column("rationale", sa.Text, nullable=True),
        # Ranking
        sa.Column("overall_score", sa.Float, nullable=True),
        sa.Column("fitment_level", sa.String(32), nullable=True),
        sa.Column("evaluation_score", sa.Float, nullable=True),
        sa.Column("ranking_version", sa.String(32), nullable=True),
        # Recruiter brief
        sa.Column("recruiter_brief", sa.Text, nullable=True),
        # Provenance
        sa.Column("pipeline_version", sa.String(32), nullable=True),
        sa.Column("llm_model", sa.String(128), nullable=True),
        sa.Column("llm_temperature", sa.Float, nullable=True),
        sa.Column("embedding_model", sa.String(128), nullable=True),
        sa.Column("embedding_dim", sa.Integer, nullable=True),
        sa.Column("hybrid_alpha", sa.Float, nullable=True),
        sa.Column("skill_graph_nodes", sa.Integer, nullable=True),
        sa.Column("skill_graph_edges", sa.Integer, nullable=True),
        sa.Column("groq_retry_attempts", sa.Integer, nullable=True),
        sa.Column("configuration_snapshot", sa.Text, nullable=True),
        # Observability
        sa.Column("tokens_used", sa.Integer, nullable=True),
        sa.Column("latency_seconds", sa.Float, nullable=True),
        sa.Column("groq_calls", sa.Text, nullable=True),
        # Error tracking
        sa.Column("error_type", sa.String(128), nullable=True),
        sa.Column("error_message", sa.Text, nullable=True),
        sa.Column("failed_stage", sa.String(128), nullable=True),
        # Timestamps
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    # Indexes for common query patterns
    op.create_index("ix_evaluations_candidate_id", "evaluations", ["candidate_id"])
    op.create_index("ix_evaluations_batch_run_id", "evaluations", ["batch_run_id"])
    op.create_index("ix_evaluations_status", "evaluations", ["status"])
    op.create_index("ix_evaluations_job_description_hash", "evaluations", ["job_description_hash"])
    op.create_index("ix_evaluations_created_at", "evaluations", ["created_at"])


def downgrade() -> None:
    op.drop_table("evaluations")
    op.drop_table("batch_runs")
    op.drop_table("candidates")
    op.execute("DROP TYPE IF EXISTS evaluationstatus")
    op.execute("DROP TYPE IF EXISTS batchrunstatus")
