"""Agents 2-4: real Groq calls grounded in extracted candidate data and
the computed hybrid score. None of these are time.sleep() + hardcoded
text — each call's output depends on what's actually in the resume."""

import json

from pydantic import ValidationError

from .config import settings
from .llm import get_groq_client  # reuse the same lazily-built client
from .observability import timed_groq_call
from .retry import retry_groq_call
from .schemas import (
    AgentOutputError,
    ExtractedResume,
    GapEvaluation,
    HybridScore,
    SkillVerificationResult,
)


@retry_groq_call(max_attempts=settings.groq_retry_attempts, base_delay=settings.groq_retry_base_delay)
def _chat_json(prompt: str, agent: str) -> dict:
    client = get_groq_client()
    with timed_groq_call(agent) as t:
        response = client.chat.completions.create(
            model=settings.groq_model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=settings.groq_temperature,
        )
    usage = getattr(response, "usage", None)
    t.record(
        tokens_in=getattr(usage, "prompt_tokens", 0) or 0,
        tokens_out=getattr(usage, "completion_tokens", 0) or 0,
    )
    return json.loads(response.choices[0].message.content)


@retry_groq_call(max_attempts=settings.groq_retry_attempts, base_delay=settings.groq_retry_base_delay)
def _chat_text(prompt: str, agent: str) -> str:
    client = get_groq_client()
    with timed_groq_call(agent) as t:
        response = client.chat.completions.create(
            model=settings.groq_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=settings.groq_temperature,
        )
    usage = getattr(response, "usage", None)
    t.record(
        tokens_in=getattr(usage, "prompt_tokens", 0) or 0,
        tokens_out=getattr(usage, "completion_tokens", 0) or 0,
    )
    return response.choices[0].message.content


def agent_skill_verification(
    candidate: ExtractedResume, score: HybridScore, job_description: str
) -> SkillVerificationResult:
    """Agent 2: distinguishes skills the candidate stated explicitly from
    skills only reached via graph adjacency, and flags weak inferences.

    Returns a validated SkillVerificationResult; if the model's output
    doesn't match the schema (missing key, malformed confidence rating,
    non-JSON), raises AgentOutputError instead of passing corrupted data
    downstream."""
    prompt = f"""You are a technical skill verifier. Given the candidate's stated
skills and which target skills were matched only via knowledge-graph adjacency
(inferred, not stated by the candidate), assess confidence in each inference.

Candidate skills (stated explicitly): {candidate.skills}
Adjacency-inferred matches (format "source -> target"): {score.inferred_matches}
Job description: {job_description}

Return strict JSON, no markdown fences:
{{
  "directly_evidenced": ["skill", ...],
  "inferred_with_confidence": [{{"skill": "...", "confidence": "high|medium|low", "reason": "..."}}],
  "weak_inferences_to_flag": ["..."]
}}"""
    try:
        raw = _chat_json(prompt, "Agent 2 — Skill Verification")
        return SkillVerificationResult(**raw)
    except (ValidationError, json.JSONDecodeError) as e:
        raise AgentOutputError(
            f"Skill verification agent returned invalid output: {e}"
        ) from e


def agent_gap_evaluation(
    candidate: ExtractedResume,
    score: HybridScore,
    verification: SkillVerificationResult,
    job_description: str,
) -> GapEvaluation:
    """Agent 3: scores four dimensions 0-100, grounded only in the data
    passed in — not fixed values, and validated via Pydantic so a
    malformed response fails loudly rather than being trusted blindly."""
    prompt = f"""You are a technical gap evaluator. Score the candidate 0-100 on
each dimension below, grounded ONLY in the data provided. Do not invent
achievements or experience not present in the input.

Candidate: {candidate.model_dump()}
Hybrid match score (0-1): {score.hybrid_score}
Skill verification: {verification}
Job description: {job_description}

Return strict JSON, no markdown fences:
{{
  "technical_depth": 0,
  "seniority_alignment": 0,
  "skill_adjacency_coverage": 0,
  "production_readiness": 0,
  "rationale": "2-3 sentences explaining the scores, referencing specifics from the input"
}}"""
    try:
        raw = _chat_json(prompt, "Agent 3 — Gap Evaluation")
        return GapEvaluation(**raw)
    except (ValidationError, json.JSONDecodeError) as e:
        raise AgentOutputError(
            f"Gap evaluation agent returned invalid output: {e}"
        ) from e


def agent_recruiter_brief(
    candidate: ExtractedResume, verification: SkillVerificationResult, gaps: GapEvaluation
) -> str:
    """Agent 4: synthesizes Agents 2-3 output into a markdown recruiter
    brief. Explicitly instructed not to invent metrics or employers."""
    prompt = f"""You are writing a recruiter decision brief. Use ONLY the data
given below — do not invent metrics, employers, or achievements.

Candidate: {candidate.model_dump()}
Skill verification: {verification}
Gap evaluation: {gaps.model_dump()}

Write a markdown report with:
- One overall recommendation line
- 2-3 top strengths (cite specific evidence from the input)
- 2-3 risk factors
- 2 candidate-specific L1 technical screening questions    Keep it under 250 words."""
    return _chat_text(prompt, "Agent 4 — Recruiter Brief")
