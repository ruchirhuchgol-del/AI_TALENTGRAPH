# TalentGraph AI — Architecture

## Overview

TalentGraph AI is a **production-style AI candidate evaluation platform** that combines:
- **LLM-powered resume parsing** (Groq / Llama-3.3-70B)
- **Hybrid vector-graph retrieval** (MiniLM embeddings + NetworkX skill adjacency)
- **Multi-agent analysis** (skill verification, gap evaluation, recruiter brief)
- **Deterministic ranking** (numerical scores from Agent 3, not the LLM)
- **Durable evaluation persistence** (SQLAlchemy + SQLite/PostgreSQL)

The architecture is designed so that each concern has a single owner and no
module depends on a layer above it.

```
                         ┌─────────────────────┐
                         │      Gradio UI       │
                         │   Presentation Only  │
                         └──────────┬──────────┘
                                    │
                                    ▼
                    ┌─────────────────────────────┐
                    │    CandidatePipeline       │
                    │     Application Service     │
                    └──────────────┬──────────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              │                    │                    │
              ▼                    ▼                    ▼
         ┌──────────┐        ┌──────────┐        ┌─────────────┐
         │ Parsing  │        │Retrieval │        │   Agents    │
         │ Agent 1  │        │MiniLM +  │        │ Agents 2–4  │
         └──────────┘        │Qdrant +  │        └──────┬──────┘
                            │SkillGraph│               │
                            └────┬─────┘               │
                                 │                     │
                                 └─────────┬───────────┘
                                           ▼
                                  ┌────────────────┐
                                  │ RankingEngine  │
                                  │ Deterministic  │
                                  │ Authority      │
                                  └───────┬────────┘
                                          │
                                          ▼
                              CandidateEvaluationResult
                                          │
                         ┌────────────────┼────────────────┐
                         ▼                ▼                ▼
                    Persistence       UI Results      Observability
                    SQLite/Postgres   Leaderboard      Metrics
                         │
                         ▼
                  Evaluation History
```

## Design Principles

### 1. No fabricated data (P0 invariant)

Every failure mode — missing API key, failed parse, failed validation,
network error — raises a typed exception (`GroqNotConfiguredError`,
`ParsingError`, `AgentOutputError`, `GroqTransientError`). None of them
return a plausible-looking fake candidate, fake score, or fake report.

### 2. LLM is qualitative; ranking is deterministic

The LLM provides **qualitative reasoning** (skill verification,
gap evaluation, recruiter brief). The `RankingEngine` computes
**deterministic numerical scores** from the Agent 3 gap dimensions.
The LLM never silently becomes the ranking authority.

### 3. Pipeline owns orchestration (P2 invariant)

`CandidatePipeline` is the single backend orchestration path for both
single-candidate and batch evaluation. The UI is a presentation adapter —
it formats results, but does not call agents, compute hybrid scores,
or orchestrate the evaluation sequence.

### 4. Provider abstraction (P4 invariant)

`EvaluationProvider` is the interface that the pipeline delegates to for
all LLM-dependent operations. `LiveEvaluationProvider` uses real Groq API
calls; `DemoEvaluationProvider` returns deterministic fixtures without any
external calls. This allows the application to run without a Groq API key
in demo mode while preserving the P0 invariant that no data is fabricated.

### 5. Typed error propagation

Typed exceptions flow from parsing → agents → pipeline → UI without
fabrication. The UI is responsible for error rendering; the pipeline
never catches and papers over domain errors.

## Module Responsibilities

| Module | Purpose |
|---|---|
| `app.py` | Entry point. Launches the Gradio app. No business logic. |
| `src/ui.py` | Gradio interface. Presentation only. |
| `src/pipeline.py` | `CandidatePipeline` application service. |
| `src/config.py` | Env-driven `Settings` (frozen dataclass). |
| `src/schemas.py` | Pydantic models + exception hierarchy. |
| `src/skills_graph.py` | Skill DAG + adjacency scoring + JD extraction. |
| `src/parsing.py` | Text extraction + structured Groq parsing. |
| `src/retrieval.py` | MiniLM embeddings + Qdrant + hybrid scoring. |
| `src/agents.py` | Agents 2–4: verification, gap eval, recruiter brief. |
| `src/ranking.py` | `RankingEngine` deterministic ranking authority. |
| `src/llm.py` | Shared Groq client acquisition. |
| `src/observability.py` | Per-call token/latency recording + session summaries. |
| `src/health.py` | Liveness/readiness probes. |
| `src/demo/` | Demo mode: fixtures + EvaluationProvider implementations. |
| `src/persistence/` | SQLAlchemy models + repositories. |

## Dependency Direction

```
ui
 ↓
pipeline
 ↓
parsing / retrieval / agents / ranking
 ↓
schemas / config / retry / observability / llm
```

**Forbidden edges:**
- `pipeline → ui`
- `ranking → ui`
- `agents → ui`
- `retrieval → ui`
- `parsing → ui`
