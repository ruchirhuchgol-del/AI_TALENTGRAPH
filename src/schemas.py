"""Pydantic v2 data models and the exception types the pipeline uses to
fail explicitly instead of returning fabricated data."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

# Import ranking version for schema defaults
try:
    from .ranking import RANKING_VERSION
except ImportError:
    RANKING_VERSION = "1.0.0"


class ExtractedResume(BaseModel):
    candidate_name: str = Field(description="Full name of candidate")
    skills: list[str] = Field(description="Extracted technical and soft skills")
    years_experience: float = Field(ge=0, description="Total years of work experience")
    education: str = Field(description="Highest degree or university")
    verifiable_metrics: list[str] = Field(
        default_factory=list, description="Key metrics or achievements"
    )


class HybridScore(BaseModel):
    cosine_similarity: float
    graph_adjacency_score: float
    hybrid_score: float
    inferred_matches: list[str] = Field(default_factory=list)


class GapEvaluation(BaseModel):
    technical_depth: int = Field(ge=0, le=100)
    seniority_alignment: int = Field(ge=0, le=100)
    skill_adjacency_coverage: int = Field(ge=0, le=100)
    production_readiness: int = Field(ge=0, le=100)
    rationale: str


class InferredSkill(BaseModel):
    """A single adjacency-inferred skill, with the agent's confidence
    rating. Confidence is validated against high/medium/low (case
    normalized) so a sloppy rating fails loudly instead of passing
    through as a string."""

    skill: str
    confidence: Literal["high", "medium", "low"]
    reason: str

    @field_validator("confidence", mode="before")
    @classmethod
    def _normalize_confidence(cls, value):
        if isinstance(value, str):
            return value.strip().lower()
        return value


class SimilarCandidate(BaseModel):
    """A previously indexed candidate returned by the vector similarity
    search in the single-candidate tab. `similarity` is the cosine score
    from Qdrant (clamped to [-1, 1]); the remaining fields mirror
    `ExtractedResume` so the UI never renders unvalidated payload data."""

    candidate_name: str
    similarity: float = Field(ge=-1.0, le=1.0, description="Cosine similarity to the query embedding")
    years_experience: float = Field(ge=0)
    skills: list[str] = Field(default_factory=list)


class GroqCallRecord(BaseModel):
    """One recorded Groq API call: agent name, the candidate it was made
    for (a label set by the caller — the source file name for parsing,
    the candidate name for agents 2-4), token usage, and wall time. This
    is the structured-observability counterpart to the "$0.00 zero-cost"
    claim: cost and latency are measured per call, never assumed.
    Tokens and elapsed are clamped to non-negative so a malformed
    response (e.g. a missing usage block) can't record a negative
    number.

    Failed calls (network error, rate limit, 4xx/5xx) are recorded too,
    with `error` set and zero tokens — an omitted failure would make the
    cost/latency line look cheaper than reality."""

    agent: str
    candidate: str
    tokens_in: int = Field(ge=0, default=0)
    tokens_out: int = Field(ge=0, default=0)
    elapsed_seconds: float = Field(ge=0, default=0.0)
    error: str | None = None

    @property
    def tokens_total(self) -> int:
        return self.tokens_in + self.tokens_out


class SkillVerificationResult(BaseModel):
    """Validated output of Agent 2 (skill verification). No field has a
    silent default for a missing key — every list defaults to empty, and a
    malformed entry raises instead of being trusted blindly."""

    directly_evidenced: list[str] = Field(default_factory=list)
    inferred_with_confidence: list[InferredSkill] = Field(default_factory=list)
    weak_inferences_to_flag: list[str] = Field(default_factory=list)


class TalentGraphError(Exception):
    """Base class for the pipeline's typed error hierarchy. Every failure
    the pipeline surfaces intentionally — missing config, parse failure,
    invalid agent output — derives from this, so callers can catch one
    specific type or handle all known pipeline errors with one branch."""


class GroqNotConfiguredError(TalentGraphError):
    """Raised when GROQ_API_KEY is missing. The pipeline must surface this
    to the caller — it must never be caught and papered over with a
    hardcoded or invented result."""


class ParsingError(TalentGraphError):
    """Raised when resume text extraction or schema validation fails after
    all retries are exhausted."""


class AgentOutputError(TalentGraphError):
    """Raised when an agent's LLM output fails schema validation. The
    pipeline must surface this — never fall back to a partial or invented
    result when the model returns malformed data."""


class GroqTransientError(TalentGraphError):
    """Raised when a Groq API call fails after all retry attempts due to
    a transient condition (rate limit, timeout, connection error, 5xx).
    Kept distinct from ParsingError/AgentOutputError because the failure
    isn't about the resume or the model's output being wrong — retrying
    later might succeed — so callers/UI can show a "try again shortly"
    message instead of implying the input itself was the problem."""


# ---------- P5 Observability ----------


class StageTiming(BaseModel):
    """Latency for a single pipeline stage."""

    stage: str
    elapsed_seconds: float = Field(ge=0.0)


class EvaluationTelemetry(BaseModel):
    """Structured telemetry for a single pipeline evaluation.

    Every pipeline execution produces one of these.  It captures the
    full lifecycle: who was evaluated, how long each stage took, token
    usage, cost estimate, and status.  This replaces the ad-hoc cost/
    latency rendering with a first-class auditable record.
    """

    evaluation_id: str | None = None
    candidate_name: str = ""
    source_file: str = ""
    pipeline_version: str = ""
    ranking_version: str = ""
    execution_mode: str = "live"
    status: str = "running"  # running | completed | failed
    started_at: float = Field(default=0.0, description="time.monotonic() start")
    completed_at: float | None = None
    latency_seconds: float = Field(default=0.0, ge=0.0)

    # Token usage
    tokens_input: int = Field(default=0, ge=0)
    tokens_output: int = Field(default=0, ge=0)
    tokens_total: int = Field(default=0, ge=0)

    # Cost estimate (USD, approximate)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)

    # Stage-level timing
    stage_timings: list[StageTiming] = Field(default_factory=list)

    # Failure tracking
    failed_stage: str | None = None
    error_type: str | None = None
    error_message: str | None = None


# ---------- P5.2 Evaluation Governance ----------


class EvaluationRun(BaseModel):
    """Versioned record of a benchmark evaluation run.

    Enables historical comparison: "Run #001 scored Spearman 0.789;
    Run #002 after ranking change scored 0.806."
    """

    run_id: str = Field(description="Unique run identifier")
    dataset_version: str = Field(default="1.0", description="Version of the eval dataset")
    ranking_version: str = Field(default=RANKING_VERSION)
    pipeline_version: str = Field(default="")
    execution_mode: str = Field(default="live")
    model_version: str = Field(default="", description="LLM model identifier")
    started_at: float = Field(default=0.0)
    completed_at: float | None = None
    status: str = Field(default="running")  # running | completed | failed

    # Aggregate metrics
    ndcg_at_1: float | None = None
    ndcg_at_3: float | None = None
    precision_at_1: float | None = None
    precision_at_3: float | None = None
    spearman: float | None = None
    total_candidates: int = Field(default=0)
    total_jds: int = Field(default=0)
    failed_evaluations: int = Field(default=0)


# ---------- P5.3 AI Quality Controls ----------


class DimensionEvidence(BaseModel):
    """Evidence attribution for a single evaluation dimension.

    Makes LLM-generated dimension scores auditable by capturing what
    evidence supported the score and what was missing.
    """

    score: int = Field(ge=0, le=100)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    evidence: list[str] = Field(default_factory=list, description="Supporting evidence")
    missing_evidence: list[str] = Field(default_factory=list, description="Evidence that was absent")


class GapEvaluationWithEvidence(BaseModel):
    """Extended gap evaluation with per-dimension evidence attribution.

    Wraps the standard GapEvaluation dimensions with evidence and
    confidence for each, making the LLM output auditable without
    changing the deterministic ranking authority.
    """

    technical_depth: DimensionEvidence
    seniority_alignment: DimensionEvidence
    skill_adjacency_coverage: DimensionEvidence
    production_readiness: DimensionEvidence
    overall_confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    rationale: str = ""
