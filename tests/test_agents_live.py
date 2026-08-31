"""Live tests that hit the real Groq API. Skipped automatically unless
a valid GROQ_API_KEY is set — these are NOT run in CI without a key,
and are not counted in the offline unit-test suite (`tests/test_core.py`).
"""

import os
import sys

import groq
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.agents import agent_gap_evaluation, agent_recruiter_brief, agent_skill_verification
from src.parsing import extract_pdf_text, parse_resume_with_groq
from src.retrieval import compute_hybrid_score
from src.schemas import SkillVerificationResult
from src.skills_graph import extract_target_skills


def _groq_key_is_valid() -> bool:
    """Returns True only when GROQ_API_KEY is set AND the Groq API
    accepts it. A set-but-invalid key (e.g. stale or mistyped) produces
    a hard test failure today; this check turns it into a clean skip."""
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return False
    try:
        client = groq.Groq(api_key=key)
        # Minimal call that validates the key without consuming meaningful quota.
        client.models.list()
        return True
    except groq.AuthenticationError:
        return False
    except Exception:
        # Network errors, timeouts, etc. — skip rather than fail.
        return False


requires_groq = pytest.mark.skipif(
    not _groq_key_is_valid(),
    reason="GROQ_API_KEY not set or invalid — skipping live API tests",
)

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "scripts", "sample_resumes")


@requires_groq
def test_full_pipeline_on_strong_match_sample():
    path = os.path.join(SAMPLE_DIR, "strong_match.pdf")
    jd = "Seeking an AI Engineer proficient in Python, crewAI, FastAPI, and Docker."

    raw_text = extract_pdf_text(path)
    candidate = parse_resume_with_groq(raw_text)
    assert candidate.skills  # model actually extracted something

    target_skills = extract_target_skills(jd)
    score, _vec = compute_hybrid_score(candidate, jd, target_skills)
    assert 0.0 <= score.hybrid_score <= 1.0

    verification = agent_skill_verification(candidate, score, jd)
    assert isinstance(verification, SkillVerificationResult)
    assert verification.directly_evidenced is not None

    gaps = agent_gap_evaluation(candidate, score, verification, jd)
    assert 0 <= gaps.technical_depth <= 100

    brief = agent_recruiter_brief(candidate, verification, gaps)
    assert len(brief) > 0


@requires_groq
def test_recruiter_brief_is_grounded_in_extracted_data():
    """The recruiter brief must cite the candidate's ACTUAL extracted
    data — real name and real verifiable metrics — never canned or
    invented content (the v1 bug this repo exists to prevent was exactly
    this: fake output not grounded in the resume).

    The strong_match sample contains two distinctive verifiable metrics
    ("10,000 documents/day", "99.9% uptime") that are unlikely to appear
    by chance or by paraphrase drift. The brief is asserted to contain
    the extracted name and at least one fragment of a real metric. This
    is a live end-to-end check: parse → agents 2-3 → brief, all through
    the real API.
    """
    path = os.path.join(SAMPLE_DIR, "strong_match.pdf")
    jd = "Seeking an AI Engineer proficient in Python, crewAI, FastAPI, and Docker."

    candidate = parse_resume_with_groq(extract_pdf_text(path))
    # The sample's metrics must actually be extracted, or the
    # groundedness assertion below is vacuous.
    assert candidate.verifiable_metrics, "strong_match.pdf should yield metrics"
    assert candidate.candidate_name, "extraction should include the name"

    target_skills = extract_target_skills(jd)
    score, _vec = compute_hybrid_score(candidate, jd, target_skills)
    verification = agent_skill_verification(candidate, score, jd)
    gaps = agent_gap_evaluation(candidate, score, verification, jd)
    brief = agent_recruiter_brief(candidate, verification, gaps)

    # 1. The candidate's real name must appear in the brief.
    assert candidate.candidate_name.lower() in brief.lower(), (
        f"brief does not mention the candidate: {brief[:200]}"
    )

    # 2. At least one fragment of a real verifiable metric must appear.
    #    Fragments (not whole strings) so minor model paraphrase — "10k"
    #    vs "10,000" — doesn't make a grounded brief fail. These are
    #    distinctive enough that a model would not produce them by chance.
    metric_fragments = ["10,000", "99.9%", "documents/day", "uptime"]
    assert any(f in brief.lower() for f in metric_fragments), (
        f"brief cites no real metric from the resume; fragments checked "
        f"{metric_fragments}. Brief: {brief[:300]}"
    )


@requires_groq
def test_weak_match_scores_lower_than_strong_match():
    jd = "Seeking an AI Engineer proficient in Python, crewAI, FastAPI, and Docker."
    target_skills = extract_target_skills(jd)

    strong_text = extract_pdf_text(os.path.join(SAMPLE_DIR, "strong_match.pdf"))
    weak_text = extract_pdf_text(os.path.join(SAMPLE_DIR, "weak_match.pdf"))

    strong_candidate = parse_resume_with_groq(strong_text)
    weak_candidate = parse_resume_with_groq(weak_text)

    strong_score, _ = compute_hybrid_score(strong_candidate, jd, target_skills)
    weak_score, _ = compute_hybrid_score(weak_candidate, jd, target_skills)

    assert strong_score.hybrid_score > weak_score.hybrid_score


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
