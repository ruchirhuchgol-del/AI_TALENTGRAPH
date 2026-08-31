# TalentGraph AI — Evaluation & Benchmarking

## Eval Set

- **24 candidates** × **11 job descriptions** = **264 candidate-JD evaluations**
- Skill families: frontend, security, cloud/IaC, analytics, AI/ML, general backend
- Two edge-case candidates: skill-hoarder, soft-skill-only profile
- Four described-skills profiles (prose skills with no exact node names)

## Current Results (α=0.0, graph-adjacency only)

```
nDCG@1:    1.000
nDCG@3:    0.966
P@1:       1.000
P@3:       1.000
Spearman:  0.789
```

## Honest Assessment

The keyword baseline achieves **Spearman = 0.797**, which is within noise
of the hybrid scorer's 0.789 at the default α=0.0. At α=0.4 the hybrid
Spearman peaks at 0.793 — first positive cosine signal, but still within
noise of the keyword baseline.

**The current benchmark does not demonstrate that the hybrid scorer
consistently outperforms the keyword baseline.** Therefore the benchmark
is treated as a **regression contract** rather than evidence of superiority.

This is intentional: industry-grade engineering reports weaknesses honestly.
The hybrid scorer adds semantic understanding (cosine similarity) that
matters more on larger, more diverse datasets than this eval set.

## Reproducing Results

```bash
python scripts/benchmark_scorer.py
python scripts/alpha_sweep.py
```

## Data Integrity

`validate_eval_set()` in `scripts/eval_set.py` enforces:
- Every JD grades every candidate index exactly once with a value in {0..3}
- Every `expected_order` is a strict permutation with non-increasing grades
- Never bypass validation to "fix" a benchmark number
