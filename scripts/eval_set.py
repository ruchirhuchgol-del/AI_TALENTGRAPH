"""Labeled evaluation set for the hybrid scorer.

Twenty-four candidate profiles x eleven job descriptions. Each JD has
hand-labeled graded relevance (3 = strong match, 2 = good, 1 =
partial/transferable, 0 = no match) and an expected total ordering — ties
are broken by judgment so the ordering is a strict permutation.

Four of the candidates (Nadia, Ibrahim, Elena, Miguel) deliberately
DESCRIBE their skills in prose without ever naming the graph-node skill
(e.g. "document question-answering" instead of "RAG", "multi-agent
workflows" instead of "crewAI"). Exact-keyword and graph-adjacency
matching give them ~0 credit on the JDs they genuinely fit; only the
cosine (semantic similarity) term can recognize the capability. They
were added (2026-08-16) so the cosine term's value proposition — the
profile type it is supposed to win on — is actually measurable: if
cosine helps at any HYBRID_ALPHA, it should show up on these candidates
first.

This deliberately benchmarks the SCORER (the hybrid formula), not the PDF
parser: candidates are structured ExtractedResume-shaped dicts, not raw
resume text. The labels are a judgment call, not handed-down truth — they
were written to be defensible (explicit skill overlap with each JD's
requirements). Extend the set the same way, and re-measure rather than
assume the old numbers still hold.

Coverage (added 2026-08-13): the set now includes frontend, security,
cloud/IaC, and analytics skill families (nodes added to
src/skills_graph.py), plus two edge-case candidates the scorer should
handle honestly: a skill-hoarder (many skills across families, few deep
hits on any single JD) and a soft-skill-only profile (no graph nodes at
all, so it must score 0.0 everywhere and never drag other scores down).

`validate_eval_set()` enforces structural integrity so the labels can't
silently drift: every JD must grade every candidate index exactly once
with a value in {0..3}, and expected_order must be a strict permutation
with non-increasing grades. `benchmark_scorer.py` runs it before scoring.
"""

import itertools

CANDIDATES = [
    {
        "name": "Alex Rivera",
        "role": "AI Engineer",
        "skills": [
            "Python", "crewAI", "LangGraph", "FastAPI", "Docker",
            "Qdrant", "RAG", "LLM Orchestration",
        ],
        "years": 6.0,
        "education": "MS Computer Science",
        "metrics": ["Built multi-agent system, cut processing cost 40%"],
    },
    {
        "name": "Priya Sharma",
        "role": "ML Researcher",
        "skills": ["Python", "PyTorch", "Fine-tuning", "RAG", "scikit-learn", "Vector DB"],
        "years": 5.0,
        "education": "PhD AI",
        "metrics": ["Fine-tuned a 7B model, +12% benchmark accuracy"],
    },
    {
        "name": "Tom Okafor",
        "role": "Backend Engineer",
        "skills": ["Python", "FastAPI", "Flask", "PostgreSQL", "Redis", "Docker", "REST APIs"],
        "years": 4.0,
        "education": "BS Computer Science",
        "metrics": ["APIs serving 2M requests/day at p99 < 80ms"],
    },
    {
        "name": "Sofia Chen",
        "role": "Marketing Coordinator",
        "skills": ["SEO", "Content Strategy", "Google Analytics", "Excel"],
        "years": 3.0,
        "education": "BA Marketing",
        "metrics": ["Grew organic traffic 40% YoY"],
    },
    {
        "name": "Diego Morales",
        "role": "DevOps Engineer",
        "skills": ["Docker", "Kubernetes", "GitHub Actions", "Prometheus", "Python"],
        "years": 4.0,
        "education": "BS Information Technology",
        "metrics": ["Cut deploy time 70% with CI/CD automation"],
    },
    {
        "name": "Yuki Tanaka",
        "role": "Data Scientist",
        "skills": ["Python", "PyTorch", "scikit-learn", "RAG", "FAISS", "Vector DB"],
        "years": 4.0,
        "education": "MS Statistics",
        "metrics": ["Built a retrieval pipeline over 5M documents"],
    },
    {
        "name": "Maya Patel",
        "role": "Full-Stack Engineer",
        "skills": ["Python", "Flask", "PostgreSQL", "Redis", "Docker", "REST APIs"],
        "years": 3.0,
        "education": "BS Computer Science",
        "metrics": ["Shipped a checkout service handling $1M/month"],
    },
    {
        "name": "Omar Haddad",
        "role": "Agentic Systems Engineer",
        "skills": [
            "Python", "LangGraph", "AutoGen", "Agentic Systems",
            "LLM Orchestration", "Prompt Engineering", "Qdrant", "Vector DB",
        ],
        "years": 5.0,
        "education": "MS Computer Science",
        "metrics": ["Built agent orchestration over 200+ LLM workflows"],
    },
    {
        "name": "Elena Rossi",
        "role": "MLOps Engineer",
        "skills": [
            "Python", "Docker", "Kubernetes", "GitHub Actions",
            "Prometheus", "FastAPI", "Redis",
        ],
        "years": 4.0,
        "education": "MS Data Engineering",
        "metrics": ["Automated model deployment, cut release time 60%"],
    },
    {
        "name": "Noah Kim",
        "role": "Junior LLM Engineer",
        "skills": ["Python", "RAG", "LangChain", "Prompt Engineering", "Vector DB", "LLM Orchestration"],
        "years": 2.0,
        "education": "BS Computer Science",
        "metrics": ["Built a customer-support RAG chatbot"],
    },
    {
        "name": "Liam O'Brien",
        "role": "Project Manager",
        "skills": ["Excel", "Jira", "Agile", "Stakeholder Management"],
        "years": 5.0,
        "education": "MBA",
        "metrics": ["Led cross-functional delivery of 12 releases"],
    },
    {
        "name": "Fatima Al-Sayed",
        "role": "Data Engineer",
        "skills": ["Python", "PostgreSQL", "Redis", "Docker", "Kubernetes", "PyTorch", "Machine Learning"],
        "years": 5.0,
        "education": "MS Data Engineering",
        "metrics": ["Built ETL pipelines processing 50TB/month"],
    },
    {
        "name": "Kenji Sato",
        "role": "Full-Stack Developer",
        "skills": ["React", "TypeScript", "JavaScript", "Docker", "REST APIs", "FastAPI"],
        "years": 3.0,
        "education": "BS Computer Science",
        "metrics": ["Shipped a React + FastAPI portal used by 10k users"],
    },
    {
        "name": "Amara Diallo",
        "role": "Security Engineer",
        "skills": ["Python", "Docker", "Kubernetes", "Linux", "Network Security"],
        "years": 5.0,
        "education": "MS Cybersecurity",
        "metrics": ["Led cloud infra security review for 3 major clients"],
    },
    {
        "name": "Marcus Webb",
        "role": "Senior LLM Engineer",
        "skills": [
            "Python", "RAG", "LangChain", "LangGraph", "Vector DB",
            "Qdrant", "FAISS", "Fine-tuning", "Prompt Engineering", "PyTorch",
        ],
        "years": 7.0,
        "education": "MS Computer Science",
        "metrics": ["Shipped a production RAG system serving 2M queries/month"],
    },
    {
        "name": "Grace Chen",
        "role": "Product Analyst",
        "skills": ["SQL", "Excel", "Tableau", "Python"],
        "years": 4.0,
        "education": "MBA",
        "metrics": ["Built dashboards adopted by 3 product teams"],
    },
    {
        "name": "Aria Chen",
        "role": "Frontend Engineer",
        "skills": ["React", "TypeScript", "JavaScript", "Next.js", "CSS", "REST APIs", "Docker"],
        "years": 4.0,
        "education": "BS Computer Science",
        "metrics": ["Rebuilt checkout UI, +23% conversion"],
    },
    {
        "name": "Nina Volkov",
        "role": "Cloud Platform Engineer",
        "skills": ["AWS", "Terraform", "Docker", "Kubernetes", "GitHub Actions", "Prometheus", "Linux", "Python"],
        "years": 5.0,
        "education": "MS Computer Science",
        "metrics": ["Migrated 40 services to AWS, cut infra cost 35%"],
    },
    {
        "name": "Dev Kulkarni",
        "role": "Full-Stack Generalist",
        "skills": [
            "Python", "JavaScript", "React", "TypeScript", "Docker", "Kubernetes",
            "AWS", "PostgreSQL", "Redis", "RAG", "PyTorch", "FastAPI", "Excel", "Tableau",
        ],
        "years": 6.0,
        "education": "BS Computer Science",
        "metrics": ["Shipped features across 6 product teams"],
        # Edge case: a skill-hoarder. Labels give him credit for direct
        # skill hits where he genuinely has them; the benchmark measures
        # whether the F1 precision normalizer still ranks him below
        # focused candidates on JDs where breadth doesn't help.
    },
    {
        "name": "Hana Suzuki",
        "role": "Operations Coordinator",
        "skills": ["Jira", "Agile", "Communication", "Stakeholder Management"],
        "years": 4.0,
        "education": "BA Business",
        "metrics": ["Coordinated 30+ cross-team releases"],
        # Edge case: a soft-skill-only profile. None of these are graph
        # nodes, so the scorer must give 0.0 on every JD and the
        # non-graph skills must not penalize anyone else.
    },
    {
        "name": "Nadia Rahman",
        "role": "LLM Application Engineer",
        # Described-skills profile (2026-08-16): her skills and metrics
        # describe RAG/retrieval work without ever naming the graph nodes
        # (no "RAG", "LangChain", "Vector DB"). Keyword and graph
        # matching give her ~0 credit on RAG JDs; only the cosine term
        # can recognize the capability.
        "skills": [
            "question-answering systems", "semantic search", "document pipelines",
            "prompt design", "chatbot evaluation",
        ],
        "years": 4.0,
        "education": "MS Computer Science",
        "metrics": [
            "Built a document question-answering service answering from a 2M-document knowledge base",
            "Improved answer accuracy 25% by tuning the retrieval pipeline",
        ],
    },
    {
        "name": "Ibrahim Malik",
        "role": "Agentic Systems Engineer",
        # Described-skills profile: multi-agent orchestration without
        # naming crewAI/LangGraph/Agentic Systems. Only cosine can see
        # the fit on agentic JDs.
        "skills": [
            "multi-agent workflows", "tool-use systems", "task orchestration",
            "stateful pipelines", "conversation memory",
        ],
        "years": 5.0,
        "education": "MS Computer Science",
        "metrics": [
            "Shipped an agent platform orchestrating 50+ LLM workflows with tool calling and memory",
            "Cut human-in-the-loop review time 40% with autonomous task orchestration",
        ],
    },
    {
        "name": "Elena Petrova",
        "role": "Cloud Platform Engineer",
        # Described-skills profile: AWS/Terraform/Kubernetes work without
        # naming any of them. Only cosine can see the fit on cloud/DevOps
        # JDs.
        "skills": [
            "infrastructure as code", "container orchestration", "cloud provisioning",
            "zero-downtime deploys", "monitoring dashboards",
        ],
        "years": 5.0,
        "education": "BS Information Technology",
        "metrics": [
            "Migrated 30 services to a major cloud provider using declarative infrastructure as code",
            "Cut deploy time 70% with automated container orchestration and blue-green deploys",
        ],
    },
    {
        "name": "Miguel Santos",
        "role": "Data Analyst",
        # Described-skills profile: SQL/Tableau/Excel analytics work
        # without naming any tool. Only cosine can see the fit on the
        # analyst JD.
        "skills": [
            "data storytelling", "dashboard design", "reporting automation",
            "ETL wrangling", "metrics frameworks",
        ],
        "years": 4.0,
        "education": "BA Economics",
        "metrics": [
            "Owned metrics reporting for a 40-person org and automated weekly dashboard refreshes",
            "Cut report build time 80% with a self-serve analytics workflow",
        ],
    },
]

JDS = [
    {
        "title": "Senior AI Engineer — Agentic Systems",
        "text": (
            "Seeking a Senior AI Engineer to build agentic systems. Required: "
            "Python, agentic AI frameworks (crewAI or LangGraph), LLM orchestration, "
            "vector databases (Qdrant), FastAPI, Docker."
        ),
        # grades keyed by CANDIDATES index
        "grades": {
            0: 3, 21: 3, 7: 2, 14: 2, 18: 2, 5: 2, 2: 1, 8: 1, 22: 1, 4: 1, 12: 1,
            20: 1, 6: 1, 11: 1, 13: 1, 9: 1, 1: 1, 15: 1, 17: 1, 16: 1, 3: 0, 10: 0, 19: 0, 23: 0,
        },
        # Alex > Ibrahim > Omar > Marcus > Dev > Yuki > Tom > E.Rossi >
        # E.Petrova > Diego > Kenji > Nadia > Maya > Fatima > Amara > Noah >
        # Priya > Grace > Nina > Aria > Sofia > Liam > Hana > Miguel
        "expected_order": [0, 21, 7, 14, 18, 5, 2, 8, 22, 4, 12, 20, 6, 11, 13, 9, 1, 15, 17, 16, 3, 10, 19, 23],
    },
    {
        "title": "Machine Learning Engineer — RAG & Fine-tuning",
        "text": (
            "Looking for an ML Engineer experienced in fine-tuning LLMs and "
            "building RAG pipelines with PyTorch."
        ),
        "grades": {
            1: 3, 14: 3, 5: 2, 9: 2, 18: 2, 20: 2, 0: 1, 7: 1, 11: 1, 21: 1, 2: 0, 3: 0,
            4: 0, 6: 0, 8: 0, 12: 0, 13: 0, 15: 0, 10: 0, 16: 0, 17: 0, 19: 0, 22: 0, 23: 0,
        },
        # Priya > Marcus > Yuki > Noah > Dev > Nadia > Alex > Omar > Fatima >
        # Ibrahim > Tom > Sofia > Diego > Maya > Elena > Kenji > Amara >
        # Grace > Liam > Aria > Nina > Hana > E.Petrova > Miguel
        "expected_order": [1, 14, 5, 9, 18, 20, 0, 7, 11, 21, 2, 3, 4, 6, 8, 12, 13, 15, 10, 16, 17, 19, 22, 23],
    },
    {
        "title": "Backend Engineer — Python APIs",
        "text": (
            "Backend engineer with FastAPI/Flask, PostgreSQL, Redis, Docker, "
            "REST API design."
        ),
        "grades": {
            2: 3, 6: 3, 18: 2, 8: 2, 11: 2, 12: 2, 0: 2, 16: 2, 4: 1, 13: 1,
            17: 1, 21: 1, 22: 1, 1: 0, 3: 0, 5: 0, 7: 0, 9: 0, 14: 0, 15: 0, 10: 0, 19: 0, 20: 0, 23: 0,
        },
        # Tom > Maya > Dev > Elena > Fatima > Kenji > Alex > Aria > Diego >
        # Amara > Nina > Ibrahim > E.Petrova > Priya > Sofia > Yuki > Omar >
        # Noah > Marcus > Grace > Liam > Hana > Nadia > Miguel
        "expected_order": [2, 6, 18, 8, 11, 12, 0, 16, 4, 13, 17, 21, 22, 1, 3, 5, 7, 9, 14, 15, 10, 19, 20, 23],
    },
    {
        "title": "Data Engineer — ETL & Feature Stores",
        "text": (
            "Data engineer for ETL pipelines. Required: Python, PostgreSQL, Redis, "
            "Docker, and experience with FAISS or Qdrant for feature storage."
        ),
        "grades": {
            2: 3, 6: 3, 11: 3, 18: 3, 0: 2, 8: 2, 5: 2, 14: 2, 23: 2, 20: 2, 4: 1,
            7: 1, 1: 1, 9: 1, 12: 1, 13: 1, 15: 1, 17: 1, 16: 1, 21: 1, 22: 1, 3: 0, 10: 0, 19: 0,
        },
        # Tom > Maya > Fatima > Dev > Alex > Elena > Yuki > Marcus > Miguel >
        # Nadia > Diego > Omar > Priya > Noah > Kenji > Amara > Grace > Nina >
        # Aria > Ibrahim > E.Petrova > Sofia > Liam > Hana
        "expected_order": [2, 6, 11, 18, 0, 8, 5, 14, 23, 20, 4, 7, 1, 9, 12, 13, 15, 17, 16, 21, 22, 3, 10, 19],
    },
    {
        "title": "LLM Engineer — RAG Applications",
        "text": (
            "LLM Engineer to build RAG applications. Required: Python, RAG, "
            "vector databases (FAISS or Qdrant), LangChain or LangGraph, "
            "prompt engineering."
        ),
        "grades": {
            14: 3, 9: 3, 5: 3, 20: 3, 0: 2, 7: 2, 1: 2, 18: 2, 21: 2, 2: 1, 6: 1,
            4: 1, 8: 1, 11: 1, 13: 1, 15: 1, 17: 1, 12: 0, 3: 0, 10: 0, 16: 0, 19: 0, 22: 0, 23: 0,
        },
        # Marcus > Noah > Yuki > Nadia > Alex > Omar > Priya > Dev > Ibrahim >
        # Tom > Maya > Diego > Elena > Fatima > Amara > Grace > Nina > Kenji >
        # Sofia > Liam > Aria > Hana > E.Petrova > Miguel
        "expected_order": [14, 9, 5, 20, 0, 7, 1, 18, 21, 2, 6, 4, 8, 11, 13, 15, 17, 12, 3, 10, 16, 19, 22, 23],
    },
    {
        "title": "DevOps / Platform Engineer — Kubernetes",
        "text": (
            "Platform engineer with Kubernetes, Docker, GitHub Actions, "
            "Prometheus, and Python for CI/CD automation."
        ),
        "grades": {
            4: 3, 8: 3, 17: 3, 22: 3, 11: 2, 13: 2, 18: 2, 2: 1, 0: 1, 6: 1, 12: 1,
            16: 1, 1: 1, 5: 1, 9: 1, 14: 1, 7: 1, 15: 1, 3: 0, 10: 0, 19: 0, 20: 0, 21: 0, 23: 0,
        },
        # Diego > Elena > Nina > E.Petrova > Fatima > Amara > Dev > Tom >
        # Alex > Maya > Kenji > Aria > Priya > Yuki > Noah > Marcus > Omar >
        # Grace > Sofia > Liam > Hana > Nadia > Ibrahim > Miguel
        "expected_order": [4, 8, 17, 22, 11, 13, 18, 2, 0, 6, 12, 16, 1, 5, 9, 14, 7, 15, 3, 10, 19, 20, 21, 23],
    },
    {
        "title": "Data Scientist — Modeling",
        "text": (
            "Data scientist for modeling. Required: Python, PyTorch or "
            "scikit-learn, and experience with fine-tuning models and evaluation."
        ),
        "grades": {
            1: 3, 5: 3, 14: 2, 11: 2, 18: 2, 0: 1, 8: 1, 6: 1, 2: 1,
            4: 1, 9: 1, 7: 1, 13: 1, 12: 1, 15: 1, 17: 1, 20: 1, 3: 0, 10: 0, 16: 0, 19: 0, 21: 0, 22: 0, 23: 0,
        },
        # Priya > Yuki > Marcus > Fatima > Dev > Alex > Elena > Maya > Tom >
        # Diego > Noah > Omar > Amara > Kenji > Grace > Nina > Nadia > Sofia >
        # Liam > Aria > Hana > Ibrahim > E.Petrova > Miguel
        "expected_order": [1, 5, 14, 11, 18, 0, 20, 8, 6, 2, 4, 9, 7, 13, 12, 15, 17, 3, 10, 16, 19, 21, 22, 23],
    },
    {
        "title": "Frontend Engineer — React & TypeScript",
        "text": (
            "Frontend engineer for a SaaS dashboard. Required: React, TypeScript, "
            "JavaScript, Next.js, CSS, and REST API integration."
        ),
        "grades": {
            16: 3, 18: 2, 12: 2, 6: 1, 2: 1, 0: 1, 8: 1, 1: 0, 3: 0, 4: 0,
            5: 0, 7: 0, 9: 0, 10: 0, 11: 0, 13: 0, 14: 0, 15: 0, 17: 0, 19: 0, 20: 0, 21: 0, 22: 0, 23: 0,
        },
        # Aria > Dev > Kenji > Maya > Tom > Alex > Elena > Priya > Sofia >
        # Diego > Yuki > Omar > Noah > Liam > Fatima > Amara > Marcus >
        # Grace > Nina > Hana > Nadia > Ibrahim > E.Petrova > Miguel
        "expected_order": [16, 18, 12, 6, 2, 0, 8, 1, 3, 4, 5, 7, 9, 10, 11, 13, 14, 15, 17, 19, 20, 21, 22, 23],
    },
    {
        "title": "Security Engineer — Cloud & Network Security",
        "text": (
            "Security engineer to secure AWS infrastructure. Required: Network "
            "Security, Linux, AWS, Docker, Kubernetes, Python, Cryptography."
        ),
        "grades": {
            13: 3, 17: 3, 18: 2, 4: 2, 8: 2, 11: 2, 22: 2, 0: 1, 2: 1, 6: 1, 12: 1,
            16: 1, 1: 1, 5: 1, 7: 1, 9: 1, 14: 1, 15: 1, 3: 0, 10: 0, 19: 0, 20: 0, 21: 0, 23: 0,
        },
        # Amara > Nina > Dev > Diego > Elena > Fatima > E.Petrova > Alex >
        # Tom > Maya > Kenji > Aria > Priya > Yuki > Omar > Noah > Marcus >
        # Grace > Sofia > Liam > Hana > Nadia > Ibrahim > Miguel
        "expected_order": [13, 17, 18, 4, 8, 11, 22, 0, 2, 6, 12, 16, 1, 5, 7, 9, 14, 15, 3, 10, 19, 20, 21, 23],
    },
    {
        "title": "Cloud Platform Engineer — AWS & Terraform",
        "text": (
            "Platform engineer for AWS infrastructure as code. Required: AWS, "
            "Terraform, Docker, Kubernetes, GitHub Actions, Prometheus, Linux, Python."
        ),
        "grades": {
            22: 3, 17: 3, 4: 2, 8: 2, 18: 2, 13: 2, 11: 2, 0: 1, 2: 1, 6: 1, 12: 1,
            16: 1, 1: 1, 5: 1, 7: 1, 9: 1, 14: 1, 15: 1, 3: 0, 10: 0, 19: 0, 20: 0, 21: 0, 23: 0,
        },
        # E.Petrova > Nina > Diego > Elena > Dev > Amara > Fatima > Alex >
        # Tom > Maya > Kenji > Aria > Priya > Yuki > Omar > Noah > Marcus >
        # Grace > Sofia > Liam > Hana > Nadia > Ibrahim > Miguel
        "expected_order": [22, 17, 4, 8, 18, 13, 11, 0, 2, 6, 12, 16, 1, 5, 7, 9, 14, 15, 3, 10, 19, 20, 21, 23],
    },
    {
        "title": "Product / Data Analyst — SQL & Dashboards",
        "text": (
            "Product analyst to own metrics dashboards. Required: SQL, Python, "
            "Tableau, Excel, and PostgreSQL for reporting."
        ),
        "grades": {
            23: 3, 15: 3, 18: 3, 2: 2, 6: 2, 11: 2, 1: 1, 5: 1, 9: 1, 14: 1, 0: 1,
            7: 1, 8: 1, 4: 1, 13: 1, 17: 1, 3: 1, 10: 1, 12: 0, 16: 0, 19: 0, 20: 0, 21: 0, 22: 0,
        },
        # Miguel > Grace > Dev > Tom > Maya > Fatima > Sofia > Liam > Diego >
        # Amara > Priya > Yuki > Noah > Elena > Alex > Omar > Nina >
        # Marcus > Kenji > Aria > Hana > Nadia > Ibrahim > E.Petrova
        # Grade-1 tie-break: Sofia/Liam (Excel-only) rank first — Excel is
        # the JD's named analytics tool and they demonstrably use it,
        # while the Python-only candidates have zero analytics tooling.
        # Among the Python-only group, narrower profiles rank ahead of
        # broad ones (a focused analyst beats a generalist with one
        # transferable skill); Marcus's 10-skill breadth lands last.
        "expected_order": [23, 15, 18, 2, 6, 11, 3, 10, 4, 13, 1, 5, 9, 8, 0, 7, 17, 14, 12, 16, 19, 20, 21, 22],
    },
]


def validate_eval_set(candidates=None, jds=None) -> list[str]:
    """Returns a list of integrity violations in the eval set (empty means
    valid). Enforces the invariants benchmark_scorer.py relies on:
    - candidate names are unique
    - every JD grades every candidate index exactly once, with a value in
      {0, 1, 2, 3} and no out-of-range keys
    - every expected_order is a strict permutation of all candidate indices
    - grades along expected_order are non-increasing (3s first, then 2s,
      1s, 0s) — a strictly lower grade appearing before a higher one is a
      labeling error, not a valid tie-break
    """
    candidates = CANDIDATES if candidates is None else candidates
    jds = JDS if jds is None else jds
    problems: list[str] = []
    n = len(candidates)

    names = [c["name"] for c in candidates]
    if len(set(names)) != len(names):
        problems.append("candidate names are not unique")
    for i, c in enumerate(candidates):
        for key in ("name", "role", "skills", "years", "education", "metrics"):
            if key not in c:
                problems.append(f"candidate {i} missing key '{key}'")

    for jd in jds:
        grades = jd["grades"]
        title = jd["title"]
        missing = [i for i in range(n) if i not in grades]
        extra = [i for i in grades if not (0 <= i < n)]
        bad_grade = [i for i, g in grades.items() if g not in (0, 1, 2, 3)]
        if missing:
            problems.append(f"JD '{title}': missing grades for indices {missing}")
        if extra:
            problems.append(f"JD '{title}': out-of-range grade keys {extra}")
        if bad_grade:
            problems.append(f"JD '{title}': grade values outside 0..3 at indices {bad_grade}")

        order = jd["expected_order"]
        if len(order) != n or sorted(order) != list(range(n)):
            problems.append(
                f"JD '{title}': expected_order is not a strict permutation of 0..{n - 1}"
            )
        order_grades = [grades[i] for i in order if i in grades]
        for a, b in itertools.pairwise(order_grades):
            if a < b:
                problems.append(
                    f"JD '{title}': grade increases along expected_order "
                    f"({a} before {b}) — order must be non-increasing"
                )
                break

    return problems


if __name__ == "__main__":
    import sys

    problems = validate_eval_set()
    if problems:
        print(f"eval set integrity FAILED ({len(problems)} problem(s)):")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)
    print(
        f"eval set integrity OK: {len(CANDIDATES)} candidates x {len(JDS)} JDs"
    )
