# TalentGraph AI — Ranking System

## The Ranking Authority Principle

The strongest architectural decision in TalentGraph AI is the explicit
separation between **LLM qualitative evaluation** and **deterministic
numerical ranking**.

```
LLM (Agent 3 — Gap Evaluation)
    ↓
qualitative reasoning + dimension scores (0-100)
    ↓
RankingEngine
    ↓
deterministic overall_score + fitment_level
```

The LLM provides dimension scores; the `RankingEngine` computes the final
ranking from those scores. This means the ranking is:
- **Reproducible**: Same inputs → same output (temperature=0.0)
- **Auditable**: Every score traces back to Agent 3 dimensions
- **Not fabricated**: If Agent 3 fails, the pipeline raises an exception

## Scoring Flow

### 1. Hybrid Score (retrieval phase)

```
Resume text → MiniLM embedding → cosine similarity with JD embedding
Resume text → Skill graph → graph adjacency score

hybrid_score = α × cosine + (1-α) × graph_adjacency
```

Default `α = 0.0` (graph-adjacency only). The hybrid scorer was measured
across a 24×11 eval set; at α=0.4 the Spearman correlation peaks at
0.793 vs 0.789 at α=0.0 — within noise, so cosine stays opt-in.

### 2. Agent 3 Dimension Scores

Agent 3 (Gap Evaluation) produces four dimension scores:

| Dimension | Description |
|---|---|
| Technical Depth | Core technical skill alignment |
| Seniority Alignment | Experience level fit |
| Skill Adjacency Coverage | How well adjacent skills cover requirements |
| Production Readiness | Real-world deployment capability |

Each score is 0-100, validated by Pydantic.

### 3. Overall Score (RankingEngine)

```python
# RankingEngine.calculate_evaluation_score(gaps)
overall_score = mean([
    gaps.technical_depth,
    gaps.seniority_alignment,
    gaps.skill_adjacency_coverage,
    gaps.production_readiness,
])
```

The overall score is the simple mean of the four Agent 3 dimensions,
normalized to 0-100.

### 4. Fitment Classification

| Score Range | Fitment Level |
|---|---|
| ≥ 80 | High Match |
| ≥ 60 | Moderate Match |
| ≥ 40 | Partial Match |
| < 40 | Weak Match |

## Determinism

Every Groq call passes `temperature=settings.groq_temperature` (default
0.0). This makes the LLM output as deterministic as the provider allows.
The `RankingEngine` computation is purely mathematical — it has zero
LLM dependency.

## Benchmark Contract

The ranking system is benchmarked against a 24-candidate × 11-JD eval set:

```
nDCG@1:    1.000
nDCG@3:    0.966
P@1:       1.000
P@3:       1.000
Spearman:  0.789
```

The keyword baseline achieves Spearman = 0.797. The current benchmark
is treated as a **regression contract** rather than evidence of hybrid
superiority, because the measured data does not demonstrate consistent
outperformance.
