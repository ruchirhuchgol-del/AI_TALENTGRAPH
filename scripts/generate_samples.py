"""Generates synthetic sample resumes (Strong / Moderate / Weak match
against the default JD used in the UI) as both PDF and DOCX, for manual
UI testing and the offline smoke test. All content here is clearly
fictional placeholder data — not the previous version's hardcoded
real-name fallback."""

import os

import docx
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

OUT_DIR = os.path.join(os.path.dirname(__file__), "sample_resumes")

RESUMES = {
    "strong_match.pdf": """
Jordan Ellis
AI Engineer

Experience: 4 years building agentic AI systems.
Skills: Python, crewAI, LangGraph, FastAPI, Docker, Qdrant, Pydantic, RAG, Prompt Engineering.
Education: B.Tech Computer Science, State University.
Achievements:
- Built a multi-agent crewAI pipeline handling 10,000 documents/day.
- Deployed FastAPI services on Docker/Kubernetes with 99.9% uptime.
- Reduced manual review time by automating a RAG-based document classifier.
""",
    "moderate_match.pdf": """
Sam Rivera
Backend Developer

Experience: 2 years backend development.
Skills: Python, Flask, PostgreSQL, Docker, REST APIs.
Education: BSc Information Technology.
Achievements:
- Built and maintained REST APIs for an internal inventory system.
- Introduced Docker-based deployment reducing setup time by half.
""",
    "weak_match.pdf": """
Taylor Brooks
Marketing Coordinator

Experience: 3 years in digital marketing.
Skills: SEO, Content Strategy, Google Analytics, Excel.
Education: BA Marketing.
Achievements:
- Grew organic traffic 40% year over year across managed campaigns.
- Managed a content calendar across 5 social platforms.
""",
}

# Separate candidate so DOCX-path tests aren't just re-reading the PDF
# sample under a new extension — and skills are placed in a table, to
# exercise extract_docx_text's table-cell extraction, not just paragraphs.
DOCX_STRONG_MATCH_NAME = "Priya Nandan"
DOCX_STRONG_MATCH_SKILLS = [
    "Python", "crewAI", "FastAPI", "Docker", "Qdrant", "LangGraph", "RAG",
]


def _write_pdf(filename: str, text: str) -> None:
    path = os.path.join(OUT_DIR, filename)
    c = canvas.Canvas(path, pagesize=letter)
    _, height = letter
    y = height - 72
    for line in text.strip().split("\n"):
        c.drawString(72, y, line)
        y -= 16
    c.save()
    print(f"wrote {path}")


def _write_strong_match_docx() -> None:
    """Skills live in a table (one skill per cell) rather than a
    paragraph, deliberately exercising the table-cell branch of
    extract_docx_text — a paragraph-only sample wouldn't test that path."""
    path = os.path.join(OUT_DIR, "strong_match.docx")
    document = docx.Document()
    document.add_heading(DOCX_STRONG_MATCH_NAME, level=1)
    document.add_paragraph("AI Engineer")
    document.add_paragraph("Experience: 4 years building agentic AI systems.")
    document.add_paragraph("Education: B.Tech Computer Science, State University.")

    document.add_paragraph("Skills:")
    table = document.add_table(rows=1, cols=len(DOCX_STRONG_MATCH_SKILLS))
    for cell, skill in zip(table.rows[0].cells, DOCX_STRONG_MATCH_SKILLS, strict=True):
        cell.text = skill

    document.add_paragraph("Achievements:")
    document.add_paragraph(
        "Built a multi-agent crewAI pipeline handling 10,000 documents/day.", style="List Bullet"
    )
    document.add_paragraph(
        "Deployed FastAPI services on Docker with 99.9% uptime.", style="List Bullet"
    )
    document.save(path)
    print(f"wrote {path}")


def generate():
    os.makedirs(OUT_DIR, exist_ok=True)
    for filename, text in RESUMES.items():
        _write_pdf(filename, text)
    _write_strong_match_docx()


if __name__ == "__main__":
    generate()
