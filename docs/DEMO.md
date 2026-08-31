# TalentGraph AI — Demo Mode

## Overview

Demo mode allows TalentGraph AI to run **without a Groq API key** by using
deterministic fixture data instead of live LLM inference. This makes the
application publicly demonstrable while preserving the P0 invariant that
no data is silently fabricated.

## Configuration

```bash
# Live mode (default) — requires GROQ_API_KEY
EXECUTION_MODE=live

# Demo mode — deterministic fixtures, no API key needed
EXECUTION_MODE=demo
```

## How It Works

```
EXECUTION_MODE=live          EXECUTION_MODE=demo
       │                           │
       ▼                           ▼
LiveEvaluationProvider      DemoEvaluationProvider
       │                           │
       ├── extract_text            ├── extract_text (synthetic)
       │   (PyMuPDF)              │
       ├── parse_resume            ├── parse_resume (fixture)
       │   (Groq API)             │
       ├── compute_score           ├── compute_score (fixture)
       │   (MiniLM + Qdrant)      │
       ├── verify_skills           ├── verify_skills (fixture)
       │   (Groq API)             │
       ├── evaluate_gaps           ├── evaluate_gaps (fixture)
       │   (Groq API)             │
       └── generate_brief          └── generate_brief (fixture)
           (Groq API)
```

The `EvaluationProvider` protocol defines the interface. Both providers
implement the same methods — the pipeline calls them identically regardless
of mode.

## Demo Candidates

| Tier | Name | Overall Score | Fitment |
|---|---|---|---|
| Strong | Alex Sharma (Demo) | 85.8 | High Match |
| Moderate | Jordan Rivera (Demo) | 55.0 | Moderate Match |
| Weak | Casey Morgan (Demo) | 20.0 | Weak Match |

All candidate names include "(Demo)" to be **clearly fictional**.

## Critical Invariants

1. **Demo mode never calls Groq** — all agent outputs are pre-built fixtures
2. **Demo mode is clearly labeled** — UI shows a banner identifying demo output
3. **Live mode preserves existing behavior** — no fallbacks, no fabrication
4. **Same pipeline path** — Demo and Live use the same `CandidatePipeline`
5. **Same ranking** — Demo results go through the same `RankingEngine`

## Testing

Demo mode has 33 dedicated tests covering:
- Configuration (EXECUTION_MODE env var)
- Fixtures (schema validation, score bounds, fictional names)
- Provider interface (all methods return valid data)
- Pipeline integration (deterministic output)
- No-Groq invariant (provider methods skip external calls)
- Architecture (no Gradio imports in demo module)
