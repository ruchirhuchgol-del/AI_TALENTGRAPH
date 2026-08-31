"""Sweep HYBRID_ALPHA over the labeled eval set and report aggregate
ranking metrics per alpha, so the hybrid weight is chosen from data
instead of assumed (the README flagged the default alpha=0.7 as
overweighting cosine; this script makes the tradeoff measurable).

Embeddings are computed once per candidate/JD and reused across alphas,
so the whole sweep runs in roughly the time of one benchmark run.

Usage:
    python scripts/alpha_sweep.py [--step 0.05]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmark_scorer import ndcg_at_k, precision_at_k, spearman_rank_correlation
from eval_set import CANDIDATES, JDS, validate_eval_set

from src.retrieval import _build_candidate_embedding_text, cosine_similarity, get_embedder
from src.schemas import ExtractedResume
from src.skills_graph import extract_target_skills, graph_adjacency_score


def _candidate(index: int) -> ExtractedResume:
    c = CANDIDATES[index]
    return ExtractedResume(
        candidate_name=c["name"],
        skills=c["skills"],
        years_experience=c["years"],
        education=c["education"],
        verifiable_metrics=c["metrics"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=float, default=0.05, help="alpha step (default 0.05)")
    args = parser.parse_args()

    problems = validate_eval_set()
    if problems:
        print(f"eval set integrity FAILED ({len(problems)} problem(s)):")
        for p in problems:
            print(f"  - {p}")
        raise SystemExit(1)

    print("=== HYBRID_ALPHA sweep (24 candidates x 11 JDs) ===")
    embedder = get_embedder()

    # Embeddings are alpha-independent: compute once, reuse for every alpha.
    cand_vecs = [
        embedder.encode(_build_candidate_embedding_text(_candidate(i)))
        for i in range(len(CANDIDATES))
    ]
    jd_vecs = [embedder.encode(jd["text"]) for jd in JDS]
    target_lists = [extract_target_skills(jd["text"]) for jd in JDS]

    cos = [
        [cosine_similarity(cand_vecs[i], jd_vecs[j]) for j in range(len(JDS))]
        for i in range(len(CANDIDATES))
    ]
    adj = [
        [graph_adjacency_score(_candidate(i).skills, target_lists[j])[0] for j in range(len(JDS))]
        for i in range(len(CANDIDATES))
    ]

    alphas = [round(i * args.step, 3) for i in range(int(1.0 / args.step) + 1)]
    rows = []
    for a in alphas:
        agg = {"ndcg1": [], "ndcg3": [], "p1": [], "p3": [], "spearman": []}
        for j in range(len(JDS)):
            # Round like compute_hybrid_score does, so each row matches
            # what benchmark_scorer.py would print at that alpha.
            scores = {
                i: round(a * cos[i][j] + (1 - a) * adj[i][j], 4)
                for i in range(len(CANDIDATES))
            }
            predicted = sorted(range(len(CANDIDATES)), key=lambda i: (-scores[i], i))
            grades = [JDS[j]["grades"][i] for i in predicted]
            agg["ndcg1"].append(ndcg_at_k(grades, 1))
            agg["ndcg3"].append(ndcg_at_k(grades, 3))
            agg["p1"].append(precision_at_k(grades, 1))
            agg["p3"].append(precision_at_k(grades, 3))
            agg["spearman"].append(spearman_rank_correlation(predicted, JDS[j]["expected_order"]))
        n = len(JDS)
        rows.append(
            (
                a,
                sum(agg["ndcg1"]) / n,
                sum(agg["ndcg3"]) / n,
                sum(agg["p1"]) / n,
                sum(agg["p3"]) / n,
                sum(agg["spearman"]) / n,
            )
        )

    print(f"{'alpha':>6}  {'nDCG@1':>7}  {'nDCG@3':>7}  {'P@1':>5}  {'P@3':>5}  {'Spearman':>8}")
    for r in rows:
        print(f"{r[0]:>6.2f}  {r[1]:>7.3f}  {r[2]:>7.3f}  {r[3]:>5.2f}  {r[4]:>5.2f}  {r[5]:>8.3f}")

    best = max(rows, key=lambda r: (r[5], r[2], r[1]))
    print()
    print(
        f"Best aggregate Spearman: alpha={best[0]:.2f} "
        f"(Spearman {best[5]:.3f}, nDCG@3 {best[2]:.3f}, P@1 {best[3]:.2f})"
    )
    print("alpha=0.0 == graph-adjacency only; alpha=1.0 == cosine only.")


if __name__ == "__main__":
    main()
