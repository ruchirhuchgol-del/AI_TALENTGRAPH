"""End-to-end validation of everything that doesn't require a live Groq
call: PDF extraction, skill graph, Qdrant upsert, and error handling on a
missing API key. Prints a clear PASS/FAIL/SKIP summary — no step is
faked or skipped silently."""

import os
import sys
import tempfile

# The PASS/SKIP/FAIL markers below are emoji, which a default Windows
# console (cp1252) can't encode — without this, printing the summary
# crashes with UnicodeEncodeError after the checks already ran. Force
# UTF-8 output so the script works on any console.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Point the on-disk Qdrant store at a throwaway temp dir so this script
# never writes to (or pollutes) the real ./qdrant_data store. Must be set
# before src.config loads settings.
os.environ["QDRANT_PATH"] = tempfile.mkdtemp(prefix="talentgraph-smoke-")

from src.parsing import extract_pdf_text, get_groq_client
from src.retrieval import compute_hybrid_score, upsert_candidate
from src.schemas import ExtractedResume, GroqNotConfiguredError
from src.skills_graph import extract_target_skills

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "sample_resumes")

results = []


def check(name, fn, skip_on_network_error=False):
    try:
        fn()
        results.append((name, "PASS", ""))
    except OSError as e:
        if skip_on_network_error and "huggingface.co" in str(e):
            results.append(
                (name, "SKIP", "no access to huggingface.co in this environment to download the model")
            )
        else:
            results.append((name, "FAIL", str(e)))
    except Exception as e:  # noqa: BLE001 — a smoke script must report FAIL, not crash
        results.append((name, "FAIL", str(e)))


def check_pdf_extraction():
    path = os.path.join(SAMPLE_DIR, "strong_match.pdf")
    text = extract_pdf_text(path)
    assert "Jordan Ellis" in text and "crewAI" in text


def check_missing_key_raises_not_fakes():
    os.environ.pop("GROQ_API_KEY", None)
    import src.config as config_module
    import src.llm as llm_module
    import src.parsing as parsing_module

    config_module.settings = config_module.load_settings()
    parsing_module.settings = config_module.settings
    llm_module.settings = config_module.settings
    llm_module._groq_client = None
    try:
        get_groq_client()
        raise AssertionError("expected GroqNotConfiguredError, got no error")
    except GroqNotConfiguredError:
        pass  # expected


def check_hybrid_scoring_and_qdrant_upsert():
    candidate = ExtractedResume(
        candidate_name="Jordan Ellis",
        skills=["Python", "crewAI", "FastAPI", "Docker"],
        years_experience=4.0,
        education="B.Tech CS",
    )
    jd = "Seeking an AI Engineer proficient in Python, crewAI, FastAPI, and Docker."
    target_skills = extract_target_skills(jd)
    score, vec = compute_hybrid_score(candidate, jd, target_skills)
    assert 0.0 <= score.hybrid_score <= 1.0
    upsert_candidate(point_id=1, vector=vec, candidate=candidate)


def main():
    check("PDF extraction (PyMuPDF)", check_pdf_extraction)
    check("Missing API key raises, does not fake", check_missing_key_raises_not_fakes)

    check(
        "Hybrid scoring + Qdrant upsert (requires MiniLM download)",
        check_hybrid_scoring_and_qdrant_upsert,
        skip_on_network_error=True,
    )

    print("\n=== Smoke Test Summary ===")
    all_pass = True
    for name, status, detail in results:
        marker = {"PASS": "✅", "SKIP": "⏭️ "}.get(status, "❌")
        print(f"{marker} {status:5s} — {name}" + (f"  ({detail})" if detail else ""))
        if status == "FAIL":
            all_pass = False

    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
