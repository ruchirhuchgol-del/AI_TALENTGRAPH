"""Deterministic fixture data for demo mode.

All candidates are clearly fictional.  These fixtures exercise the same
schema validation and ranking path as live Groq calls — they just
replace the LLM output with pre-built, deterministic responses.

CRITICAL: Never use real people's names or resumes in these fixtures.
"""

from __future__ import annotations

from ..schemas import (
    ExtractedResume,
    GapEvaluation,
    HybridScore,
    InferredSkill,
    SkillVerificationResult,
)

# ---------------------------------------------------------------------------
# Candidate profiles
# ---------------------------------------------------------------------------

STRONG_CANDIDATE = ExtractedResume(
    candidate_name="Alex Sharma (Demo)",
    skills=[
        "Python",
        "FastAPI",
        "Docker",
        "PyTorch",
        "LangChain",
        "PostgreSQL",
        "AWS",
    ],
    years_experience=5.5,
    education="M.S. Computer Science, Stanford University",
    verifiable_metrics=[
        "Published 3 papers on NLP",
        "Led team of 6 engineers",
    ],
)

MODERATE_CANDIDATE = ExtractedResume(
    candidate_name="Jordan Rivera (Demo)",
    skills=[
        "Python",
        "Flask",
        "SQL",
        "Git",
        "REST APIs",
    ],
    years_experience=3.0,
    education="B.S. Computer Science, UC Berkeley",
    verifiable_metrics=[
        "Deployed 3 production microservices",
    ],
)

WEAK_CANDIDATE = ExtractedResume(
    candidate_name="Casey Morgan (Demo)",
    skills=[
        "JavaScript",
        "HTML",
        "CSS",
        "React",
    ],
    years_experience=1.5,
    education="B.A. Design, RISD",
    verifiable_metrics=[],
)

DEMO_CANDIDATES: dict[str, ExtractedResume] = {
    "strong": STRONG_CANDIDATE,
    "moderate": MODERATE_CANDIDATE,
    "weak": WEAK_CANDIDATE,
}

# ---------------------------------------------------------------------------
# Job description
# ---------------------------------------------------------------------------

AI_ENGINEER_JD = (
    "We are seeking an AI Engineer proficient in Python, FastAPI, PyTorch, "
    "Docker, LangChain, PostgreSQL, and AWS.  The role requires 3+ years of "
    "experience building production ML systems, strong software engineering "
    "practices, and experience with LLM-powered applications."
)

# ---------------------------------------------------------------------------
# Hybrid scores
# ---------------------------------------------------------------------------

STRONG_HYBRID_SCORE = HybridScore(
    cosine_similarity=0.92,
    graph_adjacency_score=0.85,
    hybrid_score=0.885,
    inferred_matches=["Python", "FastAPI", "Docker"],
)

MODERATE_HYBRID_SCORE = HybridScore(
    cosine_similarity=0.65,
    graph_adjacency_score=0.50,
    hybrid_score=0.575,
    inferred_matches=["Python"],
)

WEAK_HYBRID_SCORE = HybridScore(
    cosine_similarity=0.30,
    graph_adjacency_score=0.10,
    hybrid_score=0.20,
    inferred_matches=[],
)

# ---------------------------------------------------------------------------
# Agent 2 — Skill verification
# ---------------------------------------------------------------------------

STRONG_VERIFICATION = SkillVerificationResult(
    directly_evidenced=["Python", "FastAPI", "Docker", "PyTorch"],
    inferred_with_confidence=[
        InferredSkill(skill="LangChain", confidence="high", reason="Listed LangChain as a primary skill"),
        InferredSkill(
            skill="PostgreSQL",
            confidence="medium",
            reason="Database experience evident from project descriptions",
        ),
    ],
    weak_inferences_to_flag=["AWS"],
)

MODERATE_VERIFICATION = SkillVerificationResult(
    directly_evidenced=["Python", "Flask", "SQL", "Git"],
    inferred_with_confidence=[
        InferredSkill(skill="REST APIs", confidence="high", reason="Flask experience implies REST API familiarity"),
    ],
    weak_inferences_to_flag=[],
)

WEAK_VERIFICATION = SkillVerificationResult(
    directly_evidenced=["JavaScript", "HTML", "CSS", "React"],
    inferred_with_confidence=[],
    weak_inferences_to_flag=[],
)

# ---------------------------------------------------------------------------
# Agent 3 — Gap evaluation
# ---------------------------------------------------------------------------

STRONG_GAPS = GapEvaluation(
    technical_depth=85,
    seniority_alignment=90,
    skill_adjacency_coverage=80,
    production_readiness=88,
    rationale=(
        "Strong candidate with 5.5 years experience in core requirements. "
        "Directly evidenced in Python, FastAPI, Docker, and PyTorch. "
        "Strong publishing and leadership metrics."
    ),
)

MODERATE_GAPS = GapEvaluation(
    technical_depth=55,
    seniority_alignment=60,
    skill_adjacency_coverage=45,
    production_readiness=65,
    rationale=(
        "Solid Python developer but missing key technologies (PyTorch, "
        "LangChain, Docker). Flask experience provides partial overlap "
        "with FastAPI. SQL experience transfers to PostgreSQL."
    ),
)

WEAK_GAPS = GapEvaluation(
    technical_depth=20,
    seniority_alignment=15,
    skill_adjacency_coverage=10,
    production_readiness=25,
    rationale=(
        "Frontend-focused candidate with no evidence of Python, ML, "
        "or backend infrastructure skills. React experience is tangential "
        "to the role requirements."
    ),
)

# ---------------------------------------------------------------------------
# Agent 4 — Recruiter briefs
# ---------------------------------------------------------------------------

STRONG_BRIEF = (
    "**Alex Sharma (Demo)** is an exceptional candidate for this AI Engineer role. "
    "With 5.5 years of experience and direct evidence of Python, FastAPI, Docker, "
    "and PyTorch, Alex meets nearly all technical requirements. The candidate's "
    "M.S. from Stanford and publication record demonstrate deep research "
    "orientation. **Recommendation: Strong hire.**"
)

MODERATE_BRIEF = (
    "**Jordan Rivera (Demo)** is a solid mid-level developer with 3 years of "
    "Python experience. While Jordan lacks direct experience with PyTorch and "
    "LangChain, the Flask and SQL foundation provides transferable skills. "
    "**Recommendation: Consider with upskilling plan.**"
)

WEAK_BRIEF = (
    "**Casey Morgan (Demo)** is a frontend-focused developer with 1.5 years "
    "of experience. The skill set (JavaScript, React, HTML/CSS) does not align "
    "with this AI Engineer role's core requirements. **Recommendation: Not a fit "
    "for this position.**"
)

# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------

_PROFILES: dict[str, dict] = {
    "strong": {
        "candidate": STRONG_CANDIDATE,
        "hybrid_score": STRONG_HYBRID_SCORE,
        "verification": STRONG_VERIFICATION,
        "gaps": STRONG_GAPS,
        "recruiter_brief": STRONG_BRIEF,
        "overall_score": 87.5,
        "fitment_level": "Strong Match",
    },
    "moderate": {
        "candidate": MODERATE_CANDIDATE,
        "hybrid_score": MODERATE_HYBRID_SCORE,
        "verification": MODERATE_VERIFICATION,
        "gaps": MODERATE_GAPS,
        "recruiter_brief": MODERATE_BRIEF,
        "overall_score": 55.0,
        "fitment_level": "Moderate Match",
    },
    "weak": {
        "candidate": WEAK_CANDIDATE,
        "hybrid_score": WEAK_HYBRID_SCORE,
        "verification": WEAK_VERIFICATION,
        "gaps": WEAK_GAPS,
        "recruiter_brief": WEAK_BRIEF,
        "overall_score": 20.0,
        "fitment_level": "Weak Match",
    },
}


def get_demo_profile(tier: str = "strong") -> dict:
    """Returns the fixture data for a given candidate tier.

    Tiers: "strong", "moderate", "weak".
    Returns a dict with keys: candidate, hybrid_score, verification,
    gaps, recruiter_brief, overall_score, fitment_level.
    """
    if tier not in _PROFILES:
        raise ValueError(
            f"Unknown demo tier {tier!r}. Valid tiers: {', '.join(sorted(_PROFILES))}"
        )
    return _PROFILES[tier].copy()
