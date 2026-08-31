"""Generate demo resume PDFs for TalentGraph AI presentation.

Creates three deterministic PDF resumes (strong, moderate, weak fit)
in demo/candidates/ for the presentation scenario.

Usage:
    python scripts/generate_demo_resumes.py
"""

from __future__ import annotations

import os

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False


def _write_text_resume(filename: str, content: str) -> str:
    """Fallback: write a plain text file when reportlab isn't available."""
    path = os.path.join("demo", "candidates", filename.replace(".pdf", ".txt"))
    with open(path, "w") as f:
        f.write(content)
    return path


def _write_pdf_resume(filename: str, content: str) -> str:
    """Write a PDF resume using reportlab."""
    path = os.path.join("demo", "candidates", filename)
    c = canvas.Canvas(path, pagesize=letter)
    _width, height = letter

    y = height - 50
    for line in content.split("\n"):
        if y < 50:
            c.showPage()
            y = height - 50
        if line.startswith("==="):
            c.setFont("Helvetica-Bold", 16)
            c.drawString(50, y, line.replace("=", "").strip())
            y -= 25
        elif line.startswith("---"):
            c.setFont("Helvetica-Bold", 12)
            c.drawString(50, y, line.replace("-", "").strip())
            y -= 20
        elif line.strip():
            c.setFont("Helvetica", 10)
            c.drawString(50, y, line)
            y -= 14
        else:
            y -= 10

    c.save()
    return path


STRONG_RESUME = """=== ALEX SHARMA ===

Contact: alex.sharma@email.com | LinkedIn: linkedin.com/in/alexsharma

--- Summary ---
Senior AI Engineer with 5.5 years of experience building production ML systems.
Published 3 papers on NLP and led a team of 6 engineers. M.S. Computer Science from Stanford University.

--- Skills ---
Python, FastAPI, Docker, PyTorch, LangChain, PostgreSQL, AWS, Kubernetes, Git, REST APIs

--- Experience ---
Senior AI Engineer | TechCorp | 2022-2026
- Built production RAG pipeline with FastAPI serving 10K+ daily requests
- Led team of 6 engineers on LLM-powered customer support system
- Deployed PyTorch models on AWS with Docker containerization
- Reduced inference latency by 40% through optimization

AI Engineer | DataFlow Inc | 2020-2022
- Developed NLP models using PyTorch and Hugging Face Transformers
- Built REST APIs with FastAPI for model serving
- Implemented automated testing and CI/CD pipelines

--- Education ---
M.S. Computer Science, Stanford University, 2020
B.S. Computer Science, UC Berkeley, 2018

--- Publications ---
1. "Efficient Fine-Tuning of LLMs for Domain-Specific Tasks" (2023)
2. "Scalable RAG Systems for Enterprise Applications" (2022)
3. "Neural architectures for low-resource NLP" (2021)
"""

MODERATE_RESUME = """=== JORDAN RIVERA ===

Contact: jordan.rivera@email.com | LinkedIn: linkedin.com/in/jordanrivera

--- Summary ---
Mid-level Python developer with 3 years of experience building web applications.
Specializes in Flask and REST APIs with SQL database experience.

--- Skills ---
Python, Flask, SQL, Git, REST APIs, HTML, CSS, JavaScript

--- Experience ---
Python Developer | WebSolutions Co | 2023-2026
- Built 3 production microservices using Flask and PostgreSQL
- Implemented REST APIs for mobile application backend
- Managed database schemas and queries

Junior Developer | StartupXYZ | 2021-2023
- Developed web applications using Python and Flask
- Wrote unit tests and integration tests
- Collaborated with frontend team on API contracts

--- Education ---
B.S. Computer Science, UC Berkeley, 2021
"""

WEAK_RESUME = """=== CASEY MORGAN ===

Contact: casey.morgan@email.com | LinkedIn: linkedin.com/in/caseymorgan

--- Summary ---
Frontend-focused developer with 1.5 years of experience in web design and development.
Strong skills in React, HTML, CSS, and responsive design.

--- Skills ---
JavaScript, HTML, CSS, React, Figma, Adobe XD

--- Experience ---
Frontend Developer | DesignStudio | 2025-2026
- Built responsive web interfaces using React and CSS
- Collaborated with UX designers on component libraries
- Implemented pixel-perfect UI from Figma designs

Web Design Intern | CreativeAgency | 2024-2025
- Assisted with website redesigns using HTML/CSS
- Created responsive layouts for mobile and desktop
- Updated content management systems

--- Education ---
B.A. Design, Rhode Island School of Design (RISD), 2024
"""


def main() -> None:
    os.makedirs("demo/candidates", exist_ok=True)

    resumes = [
        ("alex_sharma_strong.pdf", STRONG_RESUME),
        ("jordan_rivera_moderate.pdf", MODERATE_RESUME),
        ("casey_morgan_weak.pdf", WEAK_RESUME),
    ]

    for filename, content in resumes:
        if HAS_REPORTLAB:
            path = _write_pdf_resume(filename, content)
            print(f"  Created PDF: {path}")
        else:
            path = _write_text_resume(filename, content)
            print(f"  Created text (reportlab not installed): {path}")

    print("\nDemo resumes generated in demo/candidates/")
    if not HAS_REPORTLAB:
        print("  Install reportlab for PDF output: pip install reportlab")


if __name__ == "__main__":
    main()
