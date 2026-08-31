"""In-memory skill DAG and graph-adjacency scoring.

Edges encode "implies exposure to" relationships, e.g. crewAI -> LangChain
means a candidate who lists crewAI plausibly has LangChain-adjacent
knowledge even if they didn't name it explicitly.
"""

import re
from functools import cache

import networkx as nx

EDGES: list[tuple[str, str]] = [
    # Agentic AI / orchestration
    ("crewAI", "LangChain"),
    ("crewAI", "Agentic Systems"),
    ("LangGraph", "LangChain"),
    ("LangGraph", "Agentic Systems"),
    ("AutoGen", "Agentic Systems"),
    ("LangChain", "Python"),
    ("Agentic Systems", "LLM Orchestration"),
    ("LLM Orchestration", "Python"),
    # LLM / ML
    ("RAG", "Vector DB"),
    ("RAG", "LLM Orchestration"),
    ("Fine-tuning", "PyTorch"),
    ("Fine-tuning", "Machine Learning"),
    ("Prompt Engineering", "LLM Orchestration"),
    ("Machine Learning", "Python"),
    ("PyTorch", "Python"),
    ("scikit-learn", "Machine Learning"),
    ("sentence-transformers", "Vector DB"),
    ("sentence-transformers", "Machine Learning"),
    # Vector / retrieval
    ("Qdrant", "Vector DB"),
    ("FAISS", "Vector DB"),
    ("Pinecone", "Vector DB"),
    ("NetworkX", "Python"),
    # Backend
    ("FastAPI", "Python"),
    ("FastAPI", "REST APIs"),
    ("Flask", "Python"),
    ("Flask", "REST APIs"),
    ("Django", "Python"),
    ("Pydantic", "Python"),
    # Infra / DevOps
    ("Docker", "DevOps"),
    ("Kubernetes", "DevOps"),
    ("Kubernetes", "Docker"),
    ("GitHub Actions", "DevOps"),
    ("Prometheus", "DevOps"),
    ("Redis", "Backend Infra"),
    ("PostgreSQL", "Backend Infra"),
    # Cloud / IaC
    ("AWS", "DevOps"),
    ("AWS", "Linux"),
    ("Terraform", "AWS"),
    ("Terraform", "DevOps"),
    ("Linux", "DevOps"),
    # Frontend
    ("JavaScript", "REST APIs"),
    ("TypeScript", "JavaScript"),
    ("React", "JavaScript"),
    ("React", "CSS"),
    ("Next.js", "React"),
    ("CSS", "HTML"),
    # Security
    ("Network Security", "Linux"),
    ("Network Security", "AWS"),
    ("Cryptography", "Network Security"),
    # Analytics. Note: Excel is deliberately an isolated node (no edges):
    # a chain like Excel -> Tableau -> SQL -> PostgreSQL would let a
    # single Excel skill claim adjacency credit for half an analytics
    # stack (measured on scripts/eval_set.py, 2026-08-13 — it inflated
    # Excel-only candidates above candidates with direct SQL/Tableau hits
    # on the Product Analyst JD). Excel matches directly or not at all.
    ("SQL", "PostgreSQL"),
    ("PostgreSQL", "SQL"),
    ("Tableau", "SQL"),
]


def build_skill_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_edges_from(EDGES)
    # Isolated node that matches directly but implies nothing. Excel is a
    # real requirement on analytics JDs (so it must be extractable and
    # matchable), but a chain like Excel -> Tableau -> SQL -> PostgreSQL
    # would let a single Excel skill claim adjacency credit for half an
    # analytics stack (measured on scripts/eval_set.py, 2026-08-13).
    graph.add_node("Excel")
    return graph


skill_graph = build_skill_graph()


def graph_adjacency_score(
    candidate_skills: list[str], target_skills: list[str], graph: nx.DiGraph | None = None
) -> tuple[float, list[str]]:
    """Returns (score in [0,1], list of 'source -> target' strings describing
    matches found via graph adjacency rather than an exact name match).

    Exact matches count 1.0 toward the target; adjacency-only matches
    (reachable via a directed path but not named explicitly) count 0.5,
    capturing that inferred competence is weaker evidence than stated
    competence.

    The score is the harmonic mean (F1) of recall and precision:
      recall    = weighted_matches / len(target_skills)
      precision = weighted_matches / (# candidate skills that are graph nodes)
    Normalizing by the candidate's own skill count removes the
    skill-hoarder advantage measured on scripts/eval_set.py (2026-08-13):
    listing many skills can no longer outscore a candidate whose fewer
    skills hit the targets directly. Skills that aren't graph nodes (e.g.
    soft skills) don't participate in scoring, so they don't penalize.
    """
    graph = graph or skill_graph
    if not target_skills:
        return 0.5, []

    relevant = [s for s in candidate_skills if graph.has_node(s)]
    if not relevant:
        return 0.0, []

    matches = 0.0
    inferred: list[str] = []
    for t_skill in target_skills:
        direct = any(c.lower() == t_skill.lower() for c in candidate_skills)
        if direct:
            matches += 1.0
            continue
        found_adjacent = False
        for c_skill in candidate_skills:
            if graph.has_node(c_skill) and graph.has_node(t_skill) and nx.has_path(graph, c_skill, t_skill):
                matches += 0.5
                inferred.append(f"{c_skill} -> {t_skill}")
                found_adjacent = True
                break
        if not found_adjacent:
            continue

    recall = matches / max(1, len(target_skills))
    precision = min(1.0, matches / len(relevant))
    if recall + precision == 0:
        return 0.0, []
    score = 2 * precision * recall / (precision + recall)
    return score, inferred


_WORD_ALIASES: dict[str, list[str]] = {
    # Abbreviations some graph nodes use that JDs write out in full, e.g.
    # "vector databases" for the "Vector DB" node, "backend infrastructure"
    # for "Backend Infra".
    "db": ["database", "databases"],
    "infra": ["infrastructure", "infrastructures"],
}


def _word_variants(word: str) -> list[str]:
    """Lowercased word plus its plural/singular and alias variants, so a
    node like "Vector DB" can match "vector database(s)". "es" plurals
    are only added where standard English requires them (s/x/z/ch/sh
    endings), so "rag" never becomes "rages"."""
    variants = [word, *_WORD_ALIASES.get(word, [])]
    if word.endswith(("s", "x", "z", "ch", "sh")):
        variants.append(word + "es")
    else:
        variants.append(word + "s")
    # plural -> singular (apis -> api), but only for genuine English
    # plurals. English has no two-letter plural nouns, so requiring a
    # singular of >= 3 letters cleanly separates "apis"/"actions" from
    # acronyms like "aws" — without this guard, "aws" strips to "aw"
    # and any JD containing the standalone word "aw" falsely matches
    # the AWS node (found by the 2026-08-13 code review).
    if (
        word.endswith("s")
        and len(word) > 1
        and not word.endswith(("ss", "us"))
        and len(word) - 1 >= 3
    ):
        variants.append(word[:-1])
    return list(dict.fromkeys(variants))


@cache
def _node_match_regex(node: str) -> re.Pattern:
    """Case-insensitive regex that matches a graph node name in JD text,
    tolerating plural/singular forms and hyphen/space/no-separator
    variants: "Vector DB" matches "vector databases", "VectorDB",
    "vector-db"; "Fine-tuning" matches "fine tuning" and "finetuning".
    Word boundaries still apply, so "RAG" never matches inside "storage"
    or "drag"."""
    words = re.split(r"[\s-]+", node.lower())
    parts = []
    for i, word in enumerate(words):
        variants = _word_variants(word)
        parts.append("(?:" + "|".join(re.escape(v) for v in variants) + ")")
        if i < len(words) - 1:
            parts.append(r"[\s-]*")
    return re.compile(r"\b" + "".join(parts) + r"\b", re.IGNORECASE)


def extract_target_skills(job_description: str, graph: nx.DiGraph | None = None) -> list[str]:
    """Pulls JD-mentioned skills by checking against known graph nodes.
    Deliberately simple/transparent rather than another hidden LLM call —
    if the JD mentions no graph-known skill, falls back to capitalized
    words as a rough heuristic.

    Matching is word-boundary based (so "RAG" never matches inside
    "storage" or "drag") but tolerates plural/singular and
    hyphen/space/no-separator variants, so "vector databases" and
    "VectorDB" both match the "Vector DB" node."""
    graph = graph or skill_graph
    matched = [
        node for node in graph.nodes if _node_match_regex(node).search(job_description)
    ]
    if matched:
        return matched
    return [w.strip(",.():") for w in job_description.split() if w[:1].isupper()][:8]
