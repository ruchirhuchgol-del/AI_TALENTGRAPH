# TalentGraph AI — Observability

## Per-Call Tracking

Every Groq API call (parsing + agents 2-4) is recorded with:
- **Agent name**: which component made the call
- **Candidate label**: thread-local attribution for batch concurrency
- **Tokens in/out**: actual token usage from Groq response
- **Wall time**: measured via `time.monotonic()`
- **Error message**: if the call failed (zero tokens recorded)

This drives the UI's cost/latency lines — the "$0.00 zero-cost" claim
is **measured per call**, never assumed.

## Session Summary

```python
from src.observability import session_summary

summary = session_summary()
# {
#   "calls": 12,
#   "tokens": 4281,
#   "seconds": 28.5,
#   "per_candidate": {
#     "resume.pdf": {"calls": 4, "tokens": 1420, "seconds": 9.2},
#     ...
#   }
# }
```

## UI Display

### Per-candidate cost/latency
```
**Cost/latency (measured):** 4 Groq calls · 1420 tokens in/out · 9.2s wall time · Agent 1, Agent 2, Agent 3, Agent 4
```

### Session-wide total
```
**Session total (measured):** 12 Groq calls · 4281 tokens in/out · 28.5s wall time across 3 candidate(s)
```

## Thread Safety

- `set_candidate_label()` sets a thread-local label before processing each file
- `record_groq_call()` reads the thread-local label for attribution
- Bounded ring buffer (`MAX_CALL_RECORDS=1000`) prevents memory growth

## What Is NOT Exposed

- API keys
- Candidate resume contents
- Raw LLM prompts
- Database contents
- Internal error tracebacks (only truncated messages in UI)

## Health Endpoints

```python
from src.health import liveness, readiness

liveness()   # Process alive
readiness()  # Config valid, DB reachable, Qdrant accessible
```

The readiness check does not expose sensitive information.
