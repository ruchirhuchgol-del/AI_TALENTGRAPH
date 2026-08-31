
````markdown
<div align="center">

# 🧠 TalentGraph AI

[![CI](https://github.com/ruchirhuchgol-del/Talentgraph_ai/actions/workflows/ci.yml/badge.svg)](https://github.com/ruchirhuchgol-del/Talentgraph_ai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![Version](https://img.shields.io/badge/version-6.0.0-blue)
![Tests](https://img.shields.io/badge/tests-371%20passed-brightgreen)
![Groq](https://img.shields.io/badge/Groq-Llama--3.3--70B-orange)
![Python](https://img.shields.io/badge/Python-3%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Deterministic](https://img.shields.io/badge/temperature-0.0-2ea44f)

**Explainable AI Candidate Evaluation & Ranking Platform**

</div>

Zero-cost, agentic skills-matching platform. Parses resumes locally, scores
them against a job description using a hybrid of semantic similarity and a
skill-adjacency knowledge graph, and runs a 4-agent evaluation chain (real
Groq API calls, not hardcoded output) to produce a recruiter brief.

> [!TIP]
> **How this was built — the fake-agent bug that started it:** see
> [`HOW_IT_WAS_BUILT.md`](HOW_IT_WAS_BUILT.md).

---

## 📑 Table of Contents

- [Problem](#-problem)
- [Solution](#-solution)
- [System Design Paradigms](#-system-design-paradigms)
- [Architecture](#-architecture)
- [State Diagrams](#-state-diagrams)
- [Workflow Diagrams](#-workflow-diagrams)
- [Execution Modes](#-execution-modes)
- [Evaluation Pipeline](#-evaluation-pipeline)
- [Deterministic Ranking](#-deterministic-ranking)
- [AI Agents](#-ai-agents)
- [Knowledge Graph](#-knowledge-graph)
- [Persistence](#-persistence)
- [API](#-api)
- [Observability](#-observability)
- [Security](#-security)
- [Deployment](#-deployment)
- [Evaluation Results](#-evaluation-results)
- [Demo Mode](#-demo-mode)
- [Testing](#-testing)
- [Project Structure](#-project-structure)
- [Limitations](#-limitations)
- [Future Work](#-future-work)
- [License](#-license)
- [Contributing](#-contributing)
- [Acknowledgments](#-acknowledgments)

---

## 🔍 Problem

Resume screening is repetitive, biased, and slow. Existing "AI recruitment"
tools often produce opaque scores with no explainability. TalentGraph AI
addresses this with:

- **Transparent scoring**: Every dimension score (technical depth, seniority,
  skill adjacency, production readiness) has evidence attribution
- **Deterministic ranking**: Same resume + same job description = same score,
  every time (`temperature=0.0`)
- **Hybrid retrieval**: Combines semantic similarity (MiniLM embeddings) with
  a structured skill knowledge graph (46 nodes, 52 edges)
- **Zero-cost operation**: Runs on Groq's free tier with local Qdrant storage

## 💡 Solution

TalentGraph AI implements a 4-agent evaluation pipeline:

1. **Agent 1 — Resume Parsing**: Extracts structured data from PDF/DOCX resumes
2. **Agent 2 — Skill Verification**: Validates detected skills against the job description
3. **Agent 3 — Gap Evaluation**: Scores 4 dimensions with evidence attribution
4. **Agent 4 — Recruiter Brief**: Generates a natural-language assessment

---

## 🏛️ System Design Paradigms

TalentGraph AI applies several established software design patterns:

### 🧩 1. Application Service Pattern

`CandidatePipeline` is a **thin orchestration layer** that coordinates domain
services without owning business logic. It follows the Application Service
pattern from Domain-Driven Design:

```
┌─────────────────────────────────────────────────────────┐
│                   CandidatePipeline                     │
│                   (Application Service)                  │
│                                                         │
│  Responsibilities:                                      │
│  - Orchestrate domain services in sequence              │
│  - Manage cross-cutting concerns (timeout, telemetry)   │
│  - Delegate business logic to domain services           │
│  - Never compute scores or make ranking decisions       │
└─────────────────────────────────────────────────────────┘
```

**What it does NOT do:**
- ❌ Compute `overall_score` (that's `RankingEngine`)
- ❌ Make ranking decisions (that's `RankingEngine`)
- ❌ Call LLM APIs directly (that's the provider/agents)
- ❌ Render UI (that's `ui.py`)

### 🔀 2. Provider Pattern (Strategy)

The `EvaluationProvider` protocol abstracts LLM and retrieval operations,
enabling **dependency injection** and **test doubles**:

```
                    EvaluationProvider (Protocol)
                           │
              ┌────────────┴────────────┐
              │                         │
    LiveEvaluationProvider    DemoEvaluationProvider
    (real Groq API)           (deterministic fixtures)
```

**Benefits:**
- Demo mode runs without API keys
- Tests inject mock providers
- Pipeline code is identical for both modes
- No `if demo_mode:` branches in business logic

### 🗄️ 3. Repository Pattern

Persistence uses the Repository pattern to abstract database access:

```
┌─────────────────────────────────────────┐
│           EvaluationStore (Facade)       │
│                                         │
│  ┌─────────────────┐                    │
│  │ CandidateRepo   │  Identity + dedup  │
│  └─────────────────┘                    │
│  ┌─────────────────┐                    │
│  │ EvaluationRepo  │  CRUD + queries    │
│  └─────────────────┘                    │
│  ┌─────────────────┐                    │
│  │ BatchRunRepo    │  Batch lifecycle   │
│  └─────────────────┘                    │
└─────────────────────────────────────────┘
```

### ⚡ 4. Circuit Breaker (Soft)

Retry logic implements a soft circuit breaker:
- **Transient failures** (429, 502, 503, timeout): retry with exponential backoff
- **Permanent failures** (401, 400): fail immediately, no retry
- **Budget**: Max `GROQ_RETRY_ATTEMPTS` (default 4) per call

### 🧾 5. Event Sourcing (Lightweight)

Every evaluation produces an `EvaluationTelemetry` record — a lightweight
event log capturing the full lifecycle:

```
Event: evaluation_started
  → evaluation_id, candidate_name, pipeline_version
  
Event: stage_completed
  → stage_name, elapsed_seconds
  
Event: evaluation_completed
  → tokens_total, latency_seconds, status
```

### 🔁 6. CQRS (Command-Query Separation)

- **Commands** (writes): `begin_evaluation()`, `complete_evaluation()`, `fail_evaluation()`
- **Queries** (reads): `list_recent()`, `get_candidate_history()`, `count_by_status()`

### 🧱 7. Hexagonal Architecture (Ports & Adapters)

The core domain (`pipeline`, `ranking`, `schemas`) has **no outward dependencies**.
Adapters (UI, API, persistence) depend inward:

```
         ┌──────────┐
    ┌────│   UI     │────┐
    │    └──────────┘    │
    │    ┌──────────┐    │
    ├───│   API    │────┤
    │    └──────────┘    │
    │    ┌──────────┐    │
    │    │ Persistence│   │
    │    └──────────┘    │
    │                    │
    ▼                    ▼
┌──────────────────────────────┐
│        Core Domain           │
│  pipeline / ranking / schemas│
└──────────────────────────────┘
```

---

## 🏗️ Architecture

### 🏢 High-Level System Architecture

```
                         ┌───────────────────────┐
                         │    User / Recruiter   │
                         └───────────┬───────────┘
                                     │
                    ┌────────────────┴────────────────┐
                    │                                 │
                    ▼                                 ▼
         ┌──────────────────┐              ┌──────────────────┐
         │    Gradio UI     │              │    FastAPI API   │
         │ Presentation     │              │ REST Endpoints   │
         │ Layer            │              │ Auth + Validation│
         └────────┬─────────┘              └────────┬─────────┘
                  │                                 │
                  └────────────────┬────────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────────────┐
                    │        CandidatePipeline         │
                    │       Application Service        │
                    │  (Orchestration + Cross-cutting) │
                    └───────────────┬──────────────────┘
                                    │
            ┌───────────────────────┼───────────────────────┐
            │                       │                       │
            ▼                       ▼                       ▼
     ┌─────────────┐        ┌──────────────┐        ┌──────────────┐
     │   Parsing   │        │   Retrieval  │        │    Agents    │
     │   Agent 1   │        │   MiniLM     │        │  Agents 2-4  │
     │             │        │   Qdrant     │        │  Groq / Demo │
     │ PyMuPDF     │        │   SkillGraph │        │              │
     │ python-docx │        │   46 nodes   │        │  Verify      │
     │ Groq JSON   │        │   52 edges   │        │  Gap Eval    │
     └──────┬──────┘        └──────┬───────┘        │  Brief       │
            │                      │                └──────┬───────┘
            │                      │                       │
            └──────────────────────┼───────────────────────┘
                                   │
                                   ▼
                     ┌─────────────────────────────┐
                     │       RankingEngine         │
                     │    AUTHORITATIVE            │
                     │  (Deterministic Scoring)    │
                     └─────────────┬───────────────┘
                                   │
                                   ▼
                     ┌─────────────────────────────┐
                     │  CandidateEvaluationResult  │
                     │  (Structured Output)        │
                     └─────────────┬───────────────┘
                                   │
               ┌───────────────────┼───────────────────┐
               │                   │                   │
               ▼                   ▼                   ▼
        ┌─────────────┐    ┌────────────┐    ┌──────────────┐
        │ Persistence │    │   API      │    │Observability │
        │ SQLAlchemy  │    │  Response  │    │  Telemetry   │
        │ SQLite / PG │    │  HTTP      │    │  Metrics     │
        └─────────────┘    └────────────┘    └──────────────┘
```

### 📐 Dependency Direction (Enforced by 18 Architecture Tests)

```
UI / API
    │
    ▼
CandidatePipeline
    │
    ├──▶ Parsing (Agent 1)
    ├──▶ Retrieval (MiniLM + Qdrant + SkillGraph)
    ├──▶ Agents 2-4 (Groq / Demo Provider)
    └──▶ RankingEngine
            │
            ▼
    CandidateEvaluationResult
            │
            ├──▶ Persistence (SQLAlchemy)
            ├──▶ Observability (Telemetry)
            └──▶ API Response (HTTP)
```

**Forbidden dependencies** (verified by `tests/test_architecture.py`):
- `pipeline → ui`
- `ranking → ui`
- `agents → ui`
- `parsing → ui`
- `retrieval → ui`
- `persistence → ui`

### 🌊 Data Flow Contract

```
ExtractedResume (validated)
    │
    ▼
HybridScore (computed)
    │
    ▼
SkillVerificationResult (validated)
    │
    ▼
GapEvaluation (validated)
    │
    ▼
RecruiterBrief (grounded text)
    │
    ▼
CandidateEvaluationResult (structured)
```

**Rule**: No untyped dict crosses a module boundary if a schema exists.

---

## 🔄 State Diagrams

### 🚦 Evaluation Lifecycle State Machine

```
                    ┌──────────────────┐
                    │                  │
                    ▼                  │
        ┌─────────────────────┐       │
        │                     │       │
        │      RUNNING        │       │
        │                     │       │
        └─────────┬───────────┘       │
                  │                   │
         ┌────────┴────────┐          │
         │                 │          │
         ▼                 ▼          │
┌─────────────────┐ ┌─────────────────┐
│                 │ │                 │
│    COMPLETED    │ │     FAILED      │
│                 │ │                 │
└─────────────────┘ └─────────────────┘
```

**State transitions:**
- `RUNNING` → `COMPLETED`: All agents succeed, ranking computed
- `RUNNING` → `FAILED`: Any typed exception (ParsingError, AgentOutputError, etc.)

**Failure metadata persisted:**
```python
{
    "status": "FAILED",
    "error_type": "ParsingError",
    "error_message": "PDF text extraction failed",
    "failed_stage": "parse_resume"
}
```

### 🎚️ Execution Mode State Machine

```
                    ┌──────────────────┐
                    │                  │
                    ▼                  │
        ┌─────────────────────┐       │
        │                     │       │
        │    CONFIGURING      │       │
        │                     │       │
        └─────────┬───────────┘       │
                  │                   │
         ┌────────┴────────┐          │
         │                 │          │
         ▼                 ▼          │
┌─────────────────┐ ┌─────────────────┐
│                 │ │                 │
│   LIVE MODE     │ │   DEMO MODE     │
│                 │ │                 │
│  Groq API Key   │ │  No API Key     │
│  Real LLM calls │ │  Fixtures only  │
│  Retry/Timeout  │ │  Deterministic  │
│                 │ │                 │
└─────────────────┘ └─────────────────┘
```

**Mode selection:**
- `EXECUTION_MODE=live` → `LiveEvaluationProvider` (requires `GROQ_API_KEY`)
- `EXECUTION_MODE=demo` → `DemoEvaluationProvider` (no API key needed)

### ⏳ Retry State Machine

```
                    ┌──────────────────┐
                    │                  │
                    ▼                  │
        ┌─────────────────────┐       │
        │                     │       │
        │     ATTEMPTING      │◄──────┤
        │                     │       │
        └─────────┬───────────┘       │
                  │                   │
         ┌────────┴────────┐          │
         │                 │          │
         ▼                 ▼          │
┌─────────────────┐ ┌─────────────────┐
│                 │ │                 │
│  SUCCESS        │ │  TRANSIENT      │
│                 │ │  FAILURE        │
│  Return result  │ │  (429/502/503)  │
│                 │ │                 │
└─────────────────┘ └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  RETRY BUDGET   │
                    │  remaining > 0? │
                    └────────┬────────┘
                             │
                    ┌────────┴────────┐
                    │                 │
                    ▼                 ▼
            ┌──────────────┐  ┌──────────────┐
            │              │  │              │
            │  RETRY       │  │  EXHAUSTED   │
            │  (backoff)   │  │              │
            │              │  │  Raise       │
            └──────────────┘  │  GroqTransient│
                              │  Error       │
                              └──────────────┘
```

**Permanent failures** (401, 400): Skip retry, fail immediately.

---

## 🧭 Workflow Diagrams

### 👤 Single Candidate Evaluation Flow

```
┌─────────────────────────────────────────────────────────────┐
│                    SINGLE CANDIDATE EVALUATION              │
└─────────────────────────────────────────────────────────────┘

    Resume PDF/DOCX
         │
         ▼
    ┌─────────────────────────────────────┐
    │ 1. PDF/DOCX Extraction              │
    │    PyMuPDF / python-docx            │
    │    Output: raw_text                 │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ 2. Resume Parsing (Agent 1)         │
    │    Groq JSON extraction             │
    │    Schema: ExtractedResume          │
    │    Retries: MAX_PARSE_RETRIES       │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ 3. Target Skill Extraction          │
    │    Graph-based keyword matching     │
    │    46 nodes, 52 edges               │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ 4. Candidate Embedding              │
    │    MiniLM-L6-v2 (384 dimensions)    │
    │    Output: candidate_vector         │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ 5. Hybrid Score Computation         │
    │    α·cosine + (1-α)·graph_adjacency │
    │    Output: HybridScore              │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ 6. Similar Candidates (optional)    │
    │    Qdrant vector search             │
    │    Output: list[SimilarCandidate]   │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ 7. Qdrant Vector Upsert             │
    │    Persist candidate embedding      │
    │    Atomic ID generation             │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ 8. Skill Verification (Agent 2)     │
    │    Groq: validate skills vs JD      │
    │    Schema: SkillVerificationResult  │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ 9. Gap Evaluation (Agent 3)         │
    │    Groq: score 4 dimensions         │
    │    Schema: GapEvaluation            │
    │    Output: 0-100 per dimension      │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ 10. Recruiter Brief (Agent 4)       │
    │     Groq: natural language summary  │
    │     Grounded in upstream data       │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ 11. Deterministic Ranking           │
    │     RankingEngine.calculate()       │
    │     overall_score = mean(dims)      │
    │     fitment_level = threshold       │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ 12. CandidateEvaluationResult       │
    │     Structured output               │
    │     + Telemetry                     │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ 13. Persistence + Observability     │
    │     EvaluationStore.complete()      │
    │     Telemetry.record()              │
    └─────────────────────────────────────┘
```

### 👥 Batch Evaluation Flow

```
┌─────────────────────────────────────────────────────────────┐
│                    BATCH EVALUATION                         │
└─────────────────────────────────────────────────────────────┘

    Resume Files [1..N]
         │
         ▼
    ┌─────────────────────────────────────┐
    │ ThreadPoolExecutor                  │
    │ (BATCH_CONCURRENCY workers)         │
    │ Default: 4 concurrent threads       │
    └─────────────────┬───────────────────┘
                      │
         ┌────────────┼────────────┐
         │            │            │
         ▼            ▼            ▼
    ┌──────────┐ ┌──────────┐ ┌──────────┐
    │ Worker 1 │ │ Worker 2 │ │ Worker 3 │
    │          │ │          │ │          │
    │ Pipeline │ │ Pipeline │ │ Pipeline │
    │ .eval()  │ │ .eval()  │ │ .eval()  │
    └────┬─────┘ └────┬─────┘ └────┬─────┘
         │            │            │
         ▼            ▼            ▼
    ┌──────────┐ ┌──────────┐ ┌──────────┐
    │ Result 1 │ │ Result 2 │ │ Result 3 │
    │ Row dict │ │ Row dict │ │ Row dict │
    └────┬─────┘ └────┬─────┘ └────┬─────┘
         │            │            │
         └────────────┼────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ DataFrame Construction              │
    │ Sort by _overall_numeric (desc)     │
    │ Drop hidden sort column             │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ Leaderboard Display                 │
    │ Rank │ Name │ Score │ Fitment │ ... │
    └─────────────────────────────────────┘
```

### 🔗 Agent Chain Detail

```
┌─────────────────────────────────────────────────────────────┐
│                    AGENT CHAIN DETAIL                       │
└─────────────────────────────────────────────────────────────┘

    ExtractedResume + HybridScore
         │
         ▼
    ┌─────────────────────────────────────┐
    │ AGENT 2: Skill Verification         │
    │                                     │
    │ Input:                              │
    │   - candidate.skills                │
    │   - job_description                 │
    │                                     │
    │ Output: SkillVerificationResult     │
    │   - directly_evidenced: [str]       │
    │   - inferred_with_confidence:       │
    │       [{skill, confidence, reason}] │
    │   - weak_inferences_to_flag: [str]  │
    │                                     │
    │ Temperature: 0.0                    │
    │ Retries: on transient failure       │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ AGENT 3: Gap Evaluation             │
    │                                     │
    │ Input:                              │
    │   - candidate (full profile)        │
    │   - hybrid_score                    │
    │   - verification (Agent 2 output)   │
    │   - job_description                 │
    │                                     │
    │ Output: GapEvaluation               │
    │   - technical_depth: 0-100          │
    │   - seniority_alignment: 0-100      │
    │   - skill_adjacency_coverage: 0-100 │
    │   - production_readiness: 0-100     │
    │   - rationale: str                  │
    │                                     │
    │ Temperature: 0.0                    │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ AGENT 4: Recruiter Brief            │
    │                                     │
    │ Input:                              │
    │   - candidate                       │
    │   - verification (Agent 2 output)   │
    │   - gaps (Agent 3 output)           │
    │                                     │
    │ Output: str (natural language)      │
    │   - Grounded in upstream data       │
    │   - References specific metrics     │
    │   - Recommendation (hire/no-hire)   │
    │                                     │
    │ Temperature: 0.0                    │
    └─────────────────────────────────────┘
```

### 📡 API Request Flow

```
┌─────────────────────────────────────────────────────────────┐
│                    API REQUEST FLOW                         │
└─────────────────────────────────────────────────────────────┘

    HTTP Request
         │
         ▼
    ┌─────────────────────────────────────┐
    │ FastAPI Router                      │
    │ POST /evaluations                   │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ Authentication Dependency           │
    │ verify_api_key(X-API-Key / Bearer)  │
    │ Constant-time comparison            │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ Input Validation                    │
    │ - File extension (PDF/DOCX)         │
    │ - File size (max 10MB)              │
    │ - JD length (10-10K chars)          │
    │ - Filename (max 255 chars)          │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ CandidatePipeline.evaluate()        │
    │ (Full evaluation pipeline)          │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ CandidateEvaluationResult           │
    │ (Structured response)               │
    └─────────────────┬───────────────────┘
                      │
                      ▼
    ┌─────────────────────────────────────┐
    │ HTTP Response (200 OK)              │
    │ + Persistence (if store enabled)    │
    └─────────────────────────────────────┘
```

### 🧯 Error Handling Flow

```
┌─────────────────────────────────────────────────────────────┐
│                    ERROR HANDLING                           │
└─────────────────────────────────────────────────────────────┘

    Pipeline Execution
         │
         ├──▶ ParsingError ──────────▶ "PDF/DOCX parsing failed"
         │
         ├──▶ GroqNotConfiguredError ▶ "API key not set"
         │
         ├──▶ AgentOutputError ──────▶ "LLM returned invalid data"
         │
         ├──▶ GroqTransientError ────▶ "Rate limited, try again"
         │
         └──▶ Exception ────────────▶ "Unexpected error"

    ┌─────────────────────────────────────┐
    │ RULE: Never fabricate data          │
    │                                     │
    │ ❌ overall_score = 0                │
    │ ❌ candidate = "Unknown"            │
    │ ❌ return <sensible-looking default>│
    │                                     │
    │ ✅ raise typed exception            │
    │ ✅ let UI/API decide how to render  │
    └─────────────────────────────────────┘
```

---

## ⚙️ Execution Modes

### ✨ Demo Mode (Presentation-Ready)

```bash
export EXECUTION_MODE=demo
python app.py
```

- **No API key required**
- Deterministic fixtures for 3 candidate tiers (strong, moderate, weak)
- Same output every time — perfect for presentations
- Clear "DEMO MODE" banner in UI
- Persistence still works if enabled

### ⚡ Live Mode

```bash
export GROQ_API_KEY=your_key_here
export EXECUTION_MODE=live
python app.py
```

- Real Groq API calls (Llama-3.3-70B)
- Retry with exponential backoff for transient failures
- Pipeline-level timeout enforcement (120s default)
- Agent-level timeout (30s default)
- Cost/latency tracking per evaluation

---

## ⛓️ Evaluation Pipeline

### 👤 Single Candidate Flow

```
Resume PDF/DOCX
    │
    ▼
PDF/DOCX Extraction (PyMuPDF / python-docx)
    │
    ▼
Resume Parsing (Agent 1 — Groq)
    │
    ▼
Target Skill Extraction (Graph-based)
    │
    ▼
Candidate Embedding (MiniLM-L6-v2)
    │
    ▼
Hybrid Score = α·cosine + (1-α)·graph_adjacency
    │
    ▼
Skill Verification (Agent 2 — Groq)
    │
    ▼
Gap Evaluation (Agent 3 — Groq)
    │
    ▼
Recruiter Brief (Agent 4 — Groq)
    │
    ▼
Deterministic Ranking (RankingEngine)
    │
    ▼
CandidateEvaluationResult
    │
    ▼
Persistence + Observability
```

### 👥 Batch Flow

```
ThreadPoolExecutor (configurable concurrency)
  │
  ├── CandidatePipeline.evaluate(candidate_1)
  ├── CandidatePipeline.evaluate(candidate_2)
  └── CandidatePipeline.evaluate(candidate_N)
          │
          ▼
    Leaderboard DataFrame (sorted by score)
```

---

## 🧮 Deterministic Ranking

`RankingEngine` is the **sole authority** for computing `overall_score` and
`fitment_level`. It calculates:

```
overall_score = mean(technical_depth, seniority_alignment,
                     skill_adjacency_coverage, production_readiness)
```

Fitment thresholds:
- **Strong Match**: `overall_score >= 75`
- **Moderate Match**: `overall_score >= 45`
- **Weak Match**: `overall_score < 45`

This is **never overridden** by the LLM, UI, or API layer.

### 🧾 Score Provenance

| Score | Producer | Deterministic | Version |
|---|---|---|---|
| Cosine similarity | MiniLM embedding | Yes | embedding model |
| Graph adjacency | NetworkX graph | Yes | graph version |
| Hybrid score | Ranking formula | Yes | ranking version |
| Technical depth | Agent 3 (LLM) | No | model + prompt |
| Seniority alignment | Agent 3 (LLM) | No | model + prompt |
| Skill adjacency coverage | Agent 3 (LLM) | No | model + prompt |
| Production readiness | Agent 3 (LLM) | No | model + prompt |
| Overall score | RankingEngine | Derived | ranking version |

---

## 🤖 AI Agents

### 📄 Agent 1 — Resume Parsing
- Extracts: name, skills, years_experience, education, verifiable_metrics
- Validates through Pydantic `ExtractedResume` model
- Retries with validation error feedback (up to `MAX_PARSE_RETRIES`)

### ✔️ Agent 2 — Skill Verification
- Validates detected skills against job description
- Returns: `directly_evidenced`, `inferred_with_confidence`, `weak_inferences_to_flag`
- Each inference has confidence level (high/medium/low)

### 📏 Agent 3 — Gap Evaluation
- Scores 4 dimensions (0-100):
  - Technical Depth
  - Seniority Alignment
  - Skill Adjacency Coverage
  - Production Readiness
- Provides rationale for each score

### ✍️ Agent 4 — Recruiter Brief
- Natural-language assessment grounded in upstream data
- References specific metrics and skills from the resume

---

## 🕸️ Knowledge Graph

`src/skills_graph.py` defines a DAG of skill-to-skill "implies exposure to"
edges. The graph currently has **46 nodes / 52 edges** across:

- **Agentic AI**: crewAI, LangChain, LangGraph, Agent Frameworks
- **Backend**: Python, FastAPI, Flask, Django, REST APIs, GraphQL
- **Frontend**: React, TypeScript, JavaScript, Next.js, CSS, HTML
- **Cloud/IaC**: AWS, Terraform, Docker, Kubernetes, Linux
- **Security**: Network Security, Cryptography
- **Analytics**: SQL, Tableau, Excel
- **ML/Vector**: PyTorch, TensorFlow, Qdrant, Vector DB, RAG

**Hybrid scoring formula:**
```
hybrid_score = α · cosine_similarity + (1 - α) · graph_adjacency_score
```

Where `graph_adjacency_score` is the F1 (harmonic mean) of:
- **Recall**: matches / target_skills
- **Precision**: matches / candidate_graph_node_skills

---

## 💾 Persistence

### 🗃️ SQLAlchemy Models

```
Candidate
  │
  └──< Evaluation
        │
        ├── status (RUNNING → COMPLETED/FAILED)
        ├── overall_score, fitment_level
        ├── error_type, failed_stage (on failure)
        ├── provenance (pipeline_version, ranking_version, ...)
        └── telemetry (tokens, latency, stage_timings)
```

### 🚦 Evaluation Lifecycle State Diagram

```
begin_evaluation()  →  Evaluation(status=RUNNING)
    │
    ├── [success] → complete_evaluation()  →  Evaluation(status=COMPLETED)
    │
    └── [failure] → fail_evaluation()      →  Evaluation(status=FAILED)
```

### 🔎 Query Methods

```python
store.evaluations.list_recent(limit=50)
store.evaluations.list_failed()
store.evaluations.count_by_status()
store.evaluations.get_candidate_history(candidate_id)
store.evaluations.list_by_date_range(start, end)
store.evaluations.list_by_pipeline_version(version)
store.evaluations.list_by_ranking_version(version)
```

---

## 🔌 API

FastAPI service with authentication and validation.

### 🛣️ Endpoints

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/health` | GET | No | Liveness probe |
| `/ready` | GET | No | Readiness probe (DB + Qdrant) |
| `/metrics` | GET | Yes | Session observability summary |
| `/evaluations` | POST | Yes | Evaluate a candidate resume |
| `/evaluations/{id}` | GET | Yes | Retrieve evaluation by ID |
| `/candidates/{id}/history` | GET | Yes | Candidate evaluation history |

### 🔑 Authentication

```bash
# Via X-API-Key header
curl -H "X-API-Key: your_key" http://localhost:8000/evaluations

# Via Bearer token
curl -H "Authorization: Bearer your_key" http://localhost:8000/evaluations
```

### ✅ Input Validation

- **Resume**: PDF/DOCX only, max 10MB, filename max 255 chars
- **Job Description**: 10-10,000 characters, UTF-8 valid
- **Batch**: Concurrent evaluation via `ThreadPoolExecutor`

---

## 📊 Observability

### ⏱️ Per-Evaluation Telemetry

```
EvaluationTelemetry
├── evaluation_id: str
├── candidate_name: str
├── pipeline_version: str
├── ranking_version: str
├── execution_mode: str (live | demo)
├── status: str (running | completed | failed)
├── started_at: float
├── completed_at: float
├── latency_seconds: float
├── tokens_input: int
├── tokens_output: int
├── tokens_total: int
├── estimated_cost_usd: float
├── stage_timings: list[StageTiming]
│   ├── resume_extraction
│   ├── resume_parsing
│   ├── target_skill_extraction
│   ├── hybrid_scoring
│   ├── qdrant_upsert
│   ├── agent_2_verification
│   ├── agent_3_gap_evaluation
│   ├── agent_4_recruiter_brief
│   └── ranking
├── failed_stage: str | None
├── error_type: str | None
└── error_message: str | None
```

### 📝 Structured Logging

```json
{
  "event": "evaluation_completed",
  "evaluation_id": "eval_abc123",
  "candidate": "Alex Sharma",
  "latency_seconds": 18.4,
  "tokens_total": 4200,
  "estimated_cost_usd": 0.0031
}
```

---

## 🛡️ Security

### 🚨 Threat Model

| Threat | Mitigation |
|---|---|
| File upload abuse | PDF/DOCX whitelist, 10MB limit |
| Prompt injection | `<resume_content>` tags, instruction separation |
| Secret leakage | API key never logged or returned in responses |
| Unauthorized access | Bearer/X-API-Key authentication |
| Database injection | SQLAlchemy ORM, parameterized queries |
| Resource exhaustion | Pipeline timeout (120s), agent timeout (30s) |
| Race conditions | Qdrant lock, atomic candidate IDs |

### 💉 Prompt Injection Defense

`_sanitize_resume_text()` in `src/parsing.py`:
- Redacts instruction-override phrases (case-insensitive)
- Neutralizes tag-closure attempts
- Wraps content in `<resume_content>` tags
- LLM instructed to treat content as data, not instructions

---

## 🚀 Deployment

### 🐳 Docker (Recommended)

```bash
# One command
docker compose up --build

# Then open http://localhost:7860
```

### 📦 Dockerfile Features

- **Non-root user**: `talentgraph` (not root)
- **CPU-only PyTorch**: ~2.4GB image (not 5GB+)
- **Pinned lockfile**: Reproducible builds
- **Alembic migrations**: Auto-run on startup

### 🧰 docker-compose.yml

```yaml
services:
  talentgraph-ai:
    build: .
    ports:
      - "127.0.0.1:7860:7860"  # localhost-only by default
    environment:
      GROQ_API_KEY: ${GROQ_API_KEY:-}
      EXECUTION_MODE: ${EXECUTION_MODE:-live}
      DATABASE_URL: sqlite:////app/talentgraph.db
    volumes:
      - hf-cache:/app/.hf-cache
      - qdrant-data:/app/qdrant_data
      - db-data:/app/talentgraph.db
```

### 🔧 Environment Variables

```bash
# Required (for live mode)
GROQ_API_KEY=your_key_here

# Execution mode
EXECUTION_MODE=live  # or "demo"

# Optional overrides
GROQ_MODEL=llama-3.3-70b-versatile
HYBRID_ALPHA=0.0
GROQ_TEMPERATURE=0.0
BATCH_CONCURRENCY=4
PIPELINE_TIMEOUT_SECONDS=120
AGENT_TIMEOUT_SECONDS=30
DATABASE_URL=sqlite:///./talentgraph.db
API_KEY=your_api_key  # for FastAPI authentication
```

---

## 📈 Evaluation Results

### 🏆 Benchmark: 24 Candidates × 11 JDs

| Metric | Result |
|---|---|
| **nDCG@1** | **1.000** |
| **nDCG@3** | **0.966** |
| **P@1** | **1.000** |
| **P@3** | **1.000** |
| **Spearman** | **0.789** |

> [!NOTE]
> These values are **measured, not asserted**. Run
> `python scripts/benchmark_scorer.py` to reproduce.

### 🎚️ HYBRID_ALPHA Sweep Results

| α | nDCG@1 | nDCG@3 | P@1 | P@3 | Spearman |
|---|---|---|---|---|---|
| 0.00 | 1.000 | 0.966 | 1.00 | 1.00 | **0.789** ← default |
| 0.05 | 1.000 | 0.966 | 1.00 | 1.00 | 0.775 |
| 0.10 | 1.000 | 0.966 | 1.00 | 1.00 | 0.774 |
| 0.15 | 1.000 | 0.966 | 1.00 | 1.00 | 0.773 |
| 0.20 | 1.000 | 0.966 | 1.00 | 1.00 | 0.773 |
| 0.25 | 1.000 | 0.966 | 1.00 | 1.00 | 0.773 |
| 0.30 | 1.000 | 0.966 | 1.00 | 1.00 | 0.784 |
| 0.35 | 1.000 | 0.966 | 1.00 | 1.00 | 0.785 |
| **0.40** | **1.000** | **0.966** | **1.00** | **1.00** | **0.793** ← best |
| 0.45 | 1.000 | 0.966 | 1.00 | 1.00 | 0.792 |
| 0.50 | 1.000 | 0.966 | 1.00 | 1.00 | 0.786 |
| 0.55 | 1.000 | 0.973 | 1.00 | 1.00 | 0.785 |
| 0.60 | 1.000 | 0.966 | 1.00 | 0.97 | 0.778 |
| 0.65 | 1.000 | 0.966 | 1.00 | 0.97 | 0.762 |
| 0.70 | 1.000 | 0.966 | 1.00 | 0.97 | 0.749 |

> [!IMPORTANT]
> **Best aggregate Spearman: α=0.40 (0.793)**
> α=0.0 = graph-adjacency only; α=1.0 = cosine only.

### ⚖️ Baseline Comparison

| Metric | TalentGraph (α=0.0) | Keyword Baseline | Delta |
|---|---|---|---|
| nDCG@1 | 1.000 | 1.000 | +0.000 |
| nDCG@3 | 0.966 | 0.964 | +0.002 |
| P@1 | 1.000 | 1.000 | +0.000 |
| P@3 | 1.000 | 1.000 | +0.000 |
| Spearman | 0.789 | 0.797 | -0.008 |

**Honest assessment**: Graph-adjacency scoring ties or slightly trails keyword
matching on aggregate Spearman. The hybrid approach's value shows on
individual candidates with described skills (prose without exact node names).

### 📋 Per-JD Breakdown

| JD | Spearman | P@3 | nDCG@3 |
|---|---|---|---|
| Agentic-AI | 0.569 | 1.00 | — |
| ML/RAG | 0.793 | 1.00 | — |
| Backend | 0.870 | 1.00 | — |
| Data Eng | 0.759 | 1.00 | — |
| LLM/RAG | 0.739 | 1.00 | 0.922 |
| DevOps | 0.803 | 1.00 | — |
| Data Sci | 0.791 | 1.00 | — |
| Frontend | 0.998 | 1.00 | — |
| Security | 0.848 | 1.00 | — |
| Cloud Platform | 0.749 | 1.00 | — |
| Product Analyst | 0.759 | 1.00 | — |

---

## 🎭 Demo Mode

### 🎬 Presentation Scenario

Three deterministic candidates for clear product demonstration:

| Candidate | Score | Fitment | Skills |
|---|---|---|---|
| Alex Sharma (Demo) | 85.8/100 | High Match | Python, FastAPI, Docker, PyTorch |
| Jordan Rivera (Demo) | 55.0/100 | Moderate Match | Python, Flask, SQL, Git |
| Casey Morgan (Demo) | 20.0/100 | Weak Match | JavaScript, React, HTML/CSS |

### ▶️ Running Demo

```bash
# Method 1: Environment variable
export EXECUTION_MODE=demo
python app.py

# Method 2: Docker
docker compose up --build
# Then set EXECUTION_MODE=demo in .env
```

### 📌 Demo Invariants

- ✅ Deterministic (same input → same output)
- ✅ No Groq API calls
- ✅ Clear "(Demo)" suffix on candidate names
- ✅ "DEMO MODE" banner in UI
- ✅ Persistence works if enabled
- ✅ RankingEngine remains authoritative

---

## 🧪 Testing

### 🏁 Test Suite Summary

```
tests/test_core.py:           158 passed
tests/test_pipeline.py:        13 passed
tests/test_ranking.py:         10 passed
tests/test_persistence.py:     28 passed
tests/test_demo.py:            33 passed
tests/test_health.py:           8 passed
tests/test_deployment.py:      22 passed
tests/test_architecture.py:    18 passed
tests/test_observability.py:   11 passed
tests/test_api.py:             10 passed
tests/test_reliability.py:     23 passed
tests/test_evaluation.py:       4 passed
tests/test_api_auth.py:        13 passed
tests/test_api_validation.py:   9 passed
tests/test_e2e.py:             11 passed
tests/test_agents_live.py:      3 skipped (no GROQ_API_KEY)
──────────────────────────────────────────────
Total:                        371 passed, 3 skipped, 0 failed
```

### 🗂️ Test Categories

| Category | Tests | What It Verifies |
|---|---|---|
| Core | 158 | Schema validation, parsing, graph, retrieval |
| Pipeline | 13 | Orchestration, error propagation, provider DI |
| Ranking | 10 | Deterministic scoring, fitment thresholds |
| Persistence | 28 | CRUD, dedup, lifecycle, queries |
| Demo | 33 | Fixtures, providers, no-Groq invariant |
| Health | 8 | Liveness, readiness, uptime |
| Deployment | 22 | Docker, env, non-root, migrations |
| Architecture | 18 | Dependency boundaries, no circular imports |
| Observability | 11 | Telemetry, stage timing, cost estimation |
| API | 10 | Endpoints, request/response |
| Reliability | 23 | Timeout, retry, backoff |
| Evaluation | 4 | Benchmark governance, schema |
| Auth | 13 | API key, bearer, constant-time compare |
| Validation | 9 | File extensions, size limits, JD limits |
| E2E | 11 | Full pipeline flow, error persistence |

### 🔍 Other Validation

```bash
# Linting
ruff check .

# Smoke test
python scripts/smoke_test.py

# Benchmark
python scripts/benchmark_scorer.py

# Alpha sweep
python scripts/alpha_sweep.py
```

---

## 📁 Project Structure

```
talentgraph-ai/
├── app.py                          # Entry point
├── src/
│   ├── __init__.py                 # Version 6.0.0
│   ├── config.py                   # Settings (env-driven, frozen)
│   ├── schemas.py                  # Pydantic models + exceptions
│   ├── pipeline.py                 # CandidatePipeline (application service)
│   ├── ranking.py                  # RankingEngine (deterministic authority)
│   ├── parsing.py                  # PDF/DOCX extraction + Groq parsing
│   ├── agents.py                   # Agents 2-4 (real Groq calls)
│   ├── retrieval.py                # MiniLM + Qdrant + hybrid scoring
│   ├── skills_graph.py             # Skill DAG (46 nodes, 52 edges)
│   ├── llm.py                      # Shared Groq client
│   ├── retry.py                    # Exponential backoff retry
│   ├── observability.py            # Per-call token/latency recording
│   ├── health.py                   # Liveness/readiness probes
│   ├── ui.py                       # Gradio interface (presentation only)
│   ├── api/
│   │   ├── __init__.py
│   │   ├── app.py                  # FastAPI endpoints
│   │   └── auth.py                 # API key authentication
│   ├── demo/
│   │   ├── __init__.py
│   │   ├── fixtures.py             # Deterministic candidate data
│   │   └── providers.py            # EvaluationProvider protocol
│   └── persistence/
│       ├── __init__.py
│       ├── database.py             # SQLAlchemy engine + session
│       ├── models.py               # ORM models (Candidate, Evaluation)
│       └── repositories.py         # CRUD + EvaluationStore facade
├── tests/                          # 371 tests (see Testing section)
├── scripts/                        # Benchmark, smoke test, demo generator
├── demo/                           # Demo resume PDFs + job descriptions
├── docs/                           # Architecture, ranking, security, etc.
├── alembic/                        # Database migrations
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements.lock
└── .env.example
```

---

## ⚠️ Limitations

- **Live accuracy is thin**: Only one real-key run has been measured. Latency
  varies with Groq free-tier load.
- **Skill extraction is simple**: `extract_target_skills()` uses keyword
  matching, not LLM-based extraction.
- **Cosine similarity is coarse**: MiniLM embeddings don't reliably map
  prose skills to graph nodes without false positives.
- **Single-user design**: No per-user rate limiting, no multi-tenant isolation.
- **No Kubernetes**: Docker Compose only. No Helm charts, no K8s manifests.

---

## 🔭 Future Work

- **P7**: Kubernetes deployment, Helm charts, horizontal scaling
- **P8**: Multi-tenant isolation, per-user quotas
- **P9**: LLM-based skill extraction (replacing keyword matching)
- **P10**: Real-time collaboration, WebSocket updates
- **P11**: Custom model fine-tuning for domain-specific evaluation

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📜 License

[MIT](LICENSE) — free to use, modify, and learn from.

---

## 🙏 Acknowledgments

- **Groq** for free-tier LLM API access
- **Qdrant** for local vector storage
- **Sentence Transformers** for MiniLM embeddings
- **NetworkX** for skill graph operations
- **Gradio** for the web interface
- **FastAPI** for the REST API
- **SQLAlchemy** for database ORM

---

<div align="center">

**TalentGraph AI** · v6.0.0 · Made with ❤️ and 🧠

⭐ If this project helped you, consider giving it a star!

</div>
````

