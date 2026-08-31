"""Benchmark the hybrid scorer against the labeled eval set in eval_set.py,
and — by default — against a naive keyword-only baseline on the same set.

Reports ranking-quality metrics per JD and in aggregate:
- nDCG@k (graded relevance)
- precision@k (relevant = grade >= 2)
- Spearman rank correlation between predicted and labeled orderings

The cosine term of the hybrid score needs the MiniLM embedder
(sentence-transformers + a huggingface.co download on first use). When it
is not available the script measures the graph-adjacency component alone
and says so explicitly — it never substitutes fabricated cosine numbers.

The keyword baseline scores each candidate as the fraction of a JD's
extracted target skills that appear as an exact (case-insensitive) match
in the candidate's stated skills list — no graph adjacency, no
embeddings. It exists so the hybrid/graph scorer's numbers have a
concrete "better than what" to be measured against, instead of standing
alone. It's intentionally the simplest thing a naive resume screener
would do, not a strawman tuned to lose.

Usage:
    python scripts/benchmark_scorer.py                 # hybrid/graph + keyword baseline (default)
    python scripts/benchmark_scorer.py --skip-baseline  # primary mode only, faster output
    python scripts/benchmark_scorer.py --baseline-only  # keyword baseline only
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from eval_set import CANDIDATES, JDS, validate_eval_set

from src.config import settings
from src.retrieval import compute_hybrid_score, get_embedder
from src.schemas import ExtractedResume
from src.skills_graph import extract_target_skills, graph_adjacency_score

RELEVANCE_THRESHOLD = 2  # grade >= 2 counts as relevant for precision@k


def _candidate(index: int) -> ExtractedResume:
    c = CANDIDATES[index]
    return ExtractedResume(
        candidate_name=c["name"],
        skills=c["skills"],
        years_experience=c["years"],
        education=c["education"],
        verifiable_metrics=c["metrics"],
    )


def _dcg(grades: list[int], k: int) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(grades[:k]))


def ndcg_at_k(predicted_grades: list[int], k: int) -> float:
    ideal = sorted(predicted_grades, reverse=True)
    idcg = _dcg(ideal, k)
    return _dcg(predicted_grades, k) / idcg if idcg > 0 else 0.0


def precision_at_k(predicted_grades: list[int], k: int) -> float:
    if k == 0:
        return 0.0
    return sum(1 for g in predicted_grades[:k] if g >= RELEVANCE_THRESHOLD) / k


def spearman_rank_correlation(predicted: list[int], expected: list[int]) -> float:
    n = len(predicted)
    pos = {candidate: i for i, candidate in enumerate(expected)}
    d2 = sum((i - pos[candidate]) ** 2 for i, candidate in enumerate(predicted))
    return 1 - (6 * d2) / (n * (n**2 - 1))


def keyword_baseline_score(candidate_skills: list[str], target_skills: list[str]) -> float:
    """Naive baseline: fraction of a JD's target skills that appear as an
    exact case-insensitive match in the candidate's stated skills — the
    simplest thing a plain keyword-matching resume screener would do.
    No partial credit for a related-but-different skill (that's exactly
    the gap the graph-adjacency term is meant to close), no semantic
    similarity (that's the cosine term's job). Mirrors
    graph_adjacency_score's "no target skills => neutral 0.5" convention
    so the two are comparable on the same scale."""
    if not target_skills:
        return 0.5
    candidate_lower = {s.lower() for s in candidate_skills}
    matches = sum(1 for t in target_skills if t.lower() in candidate_lower)
    return matches / len(target_skills)


def _primary_score_fn():
    """Returns (score_fn, mode_label). score_fn(cand, jd_text, targets) -> float.
    Tries the full hybrid score first; falls back to the graph-adjacency
    component alone if the embedder can't be loaded (e.g. no network
    access to huggingface.co), and says so explicitly rather than faking
    the cosine term."""
    try:
        get_embedder()
        mode = f"FULL hybrid (alpha={settings.hybrid_alpha}): alpha*cosine + (1-alpha)*graph_adjacency"

        def fn(cand: ExtractedResume, jd_text: str, targets: list[str]) -> float:
            score, _ = compute_hybrid_score(cand, jd_text, targets)
            return score.hybrid_score

        return fn, mode
    except Exception as e:  # noqa: BLE001 — cosine is opt-in; fall back to graph-only and say so
        mode = f"graph-adjacency component only — cosine term unavailable: {type(e).__name__}: {e}"

        def fn(cand: ExtractedResume, jd_text: str, targets: list[str]) -> float:
            adj, _ = graph_adjacency_score(cand.skills, targets)
            return adj

        return fn, mode


def _keyword_score_fn(cand: ExtractedResume, jd_text: str, targets: list[str]) -> float:
    return keyword_baseline_score(cand.skills, targets)


def _run_benchmark(score_fn, verbose: bool = False) -> tuple[dict, dict]:
    """Runs score_fn(candidate, jd_text, targets) -> float across the
    full eval set and returns (aggregate metrics, {jd_title: spearman}).
    Shared by the primary mode and the keyword baseline so both go
    through identical ranking/metric logic — the only thing that
    differs between them is score_fn."""
    agg = {"ndcg1": [], "ndcg3": [], "p1": [], "p3": [], "spearman": []}
    per_jd_spearman: dict[str, float] = {}

    for jd in JDS:
        targets = extract_target_skills(jd["text"])
        scores = {i: score_fn(_candidate(i), jd["text"], targets) for i in range(len(CANDIDATES))}
        predicted = sorted(range(len(CANDIDATES)), key=lambda i: (-scores[i], i))
        grades = [jd["grades"][i] for i in predicted]
        spearman = spearman_rank_correlation(predicted, jd["expected_order"])
        per_jd_spearman[jd["title"]] = spearman

        if verbose:
            print(f"JD: {jd['title']}")
            print(f"  extracted target skills: {targets}")
            print(
                "  predicted order: "
                + ", ".join(
                    f"{i}.{CANDIDATES[i]['name'].split()[0]}={scores[i]:.3f}" for i in predicted
                )
            )
            print(f"  grades (in predicted order): {grades}")
            print(
                f"  nDCG@1 {ndcg_at_k(grades, 1):.3f}  nDCG@3 {ndcg_at_k(grades, 3):.3f}  "
                f"P@1 {precision_at_k(grades, 1):.2f}  P@3 {precision_at_k(grades, 3):.2f}  "
                f"Spearman {spearman:.3f}"
            )
            print()

        agg["ndcg1"].append(ndcg_at_k(grades, 1))
        agg["ndcg3"].append(ndcg_at_k(grades, 3))
        agg["p1"].append(precision_at_k(grades, 1))
        agg["p3"].append(precision_at_k(grades, 3))
        agg["spearman"].append(spearman)

    n = len(JDS)
    aggregate = {k: sum(v) / n for k, v in agg.items()}
    return aggregate, per_jd_spearman


def _print_aggregate(label: str, aggregate: dict) -> None:
    print(f"{label}:")
    print(
        f"  nDCG@1 {aggregate['ndcg1']:.3f}  nDCG@3 {aggregate['ndcg3']:.3f}  "
        f"P@1 {aggregate['p1']:.2f}  P@3 {aggregate['p3']:.2f}  "
        f"Spearman {aggregate['spearman']:.3f}"
    )


def _print_comparison(primary_label: str, primary: dict, baseline: dict) -> None:
    print()
    print(f"=== Comparison: {primary_label} vs. keyword-only baseline ===")
    print(f"{'metric':<10} {'primary':>10} {'keyword':>10} {'delta':>10}")
    for key, name in (
        ("ndcg1", "nDCG@1"),
        ("ndcg3", "nDCG@3"),
        ("p1", "P@1"),
        ("p3", "P@3"),
        ("spearman", "Spearman"),
    ):
        delta = primary[key] - baseline[key]
        sign = "+" if delta >= 0 else ""
        print(f"{name:<10} {primary[key]:>10.3f} {baseline[key]:>10.3f} {sign}{delta:>9.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Only run the primary (hybrid/graph) scorer — skip the keyword baseline and comparison.",
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Only run the keyword-only baseline — skip the primary hybrid/graph scorer.",
    )
    args = parser.parse_args()

    problems = validate_eval_set()
    if problems:
        print("=== Hybrid Scorer Benchmark ===")
        print(f"eval set integrity FAILED ({len(problems)} problem(s)):")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(1)

    print("=== Hybrid Scorer Benchmark ===")
    print(f"Eval set: {len(CANDIDATES)} candidates x {len(JDS)} labeled JDs")
    print(f"Eval set integrity: OK ({len(CANDIDATES)} candidates x {len(JDS)} JDs)")

    primary_aggregate = None
    primary_label = None
    baseline_aggregate = None

    if not args.baseline_only:
        primary_fn, mode = _primary_score_fn()
        primary_label = mode.split(":")[0].split(" — ")[0].strip()
        print(f"Mode: {mode}")
        print()
        primary_aggregate, _ = _run_benchmark(primary_fn, verbose=True)
        _print_aggregate("Aggregate (mean across JDs)", primary_aggregate)

    if not args.skip_baseline and not args.baseline_only:
        print()
        print("--- Keyword-only baseline (exact substring match, no graph/embeddings) ---")
        baseline_aggregate, _ = _run_benchmark(_keyword_score_fn, verbose=False)
        _print_aggregate("Aggregate (mean across JDs)", baseline_aggregate)

    if args.baseline_only:
        print()
        print("--- Keyword-only baseline (exact substring match, no graph/embeddings) ---")
        baseline_aggregate, _ = _run_benchmark(_keyword_score_fn, verbose=True)
        _print_aggregate("Aggregate (mean across JDs)", baseline_aggregate)

    if primary_aggregate is not None and baseline_aggregate is not None:
        _print_comparison(primary_label, primary_aggregate, baseline_aggregate)


if __name__ == "__main__":
    main()
