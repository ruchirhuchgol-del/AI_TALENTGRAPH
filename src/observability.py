"""Per-Groq-call cost/latency observability.

Records every LLM call (agent, candidate label, tokens in/out, wall time)
into a thread-safe session store and logs each call with structured
fields. The UI reads the store to surface a per-candidate cost/latency
line, so the \"$0.00 zero-cost\" claim is measured per call rather than
assumed.

A thread-local `candidate` label makes attribution correct under batch
concurrency: each worker thread sets the label for the file it's
processing, and every call made on that thread records under that label.

The store is a bounded ring buffer: at most `MAX_CALL_RECORDS` records
are kept (oldest evicted first), so a long-running or batch-heavy
session can't accumulate one record per LLM call forever — each record
carries an error string, and unbounded growth would be a slow memory
leak. The session-wide cost line therefore reflects the retained window,
not the full session history once the cap is reached; per-candidate
attribution stays exact for any candidate whose calls are still in the
window (the UI reads the store immediately after a candidate finishes,
so the just-evaluated candidate's line is always complete).
"""

import logging
import threading
import time
from collections import deque

from .schemas import GroqCallRecord

logger = logging.getLogger(__name__)

# Bounded retention for the session store (see module docstring).
MAX_CALL_RECORDS = 1000

_calls: deque[GroqCallRecord] = deque(maxlen=MAX_CALL_RECORDS)
_lock = threading.Lock()
_local = threading.local()


def set_candidate_label(label: str) -> None:
    """Sets the thread-local candidate label for subsequent calls on this
    thread. Batch workers call this before processing a file so each
    thread's Groq calls attribute to the right candidate."""
    _local.candidate = label


def _current_label() -> str:
    return getattr(_local, "candidate", "(unknown)")


def record_groq_call(
    agent: str,
    tokens_in: int,
    tokens_out: int,
    elapsed_seconds: float,
    candidate: str | None = None,
    error: str | None = None,
) -> GroqCallRecord:
    """Records one Groq call (completed or failed) and returns the
    record. Values are validated through GroqCallRecord (non-negative)
    so a malformed response can't poison the totals. A failed call is
    recorded with zero tokens and its error message, so the
    cost/latency line reflects reality instead of silently omitting it."""
    record = GroqCallRecord(
        agent=agent,
        candidate=candidate if candidate is not None else _current_label(),
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        elapsed_seconds=elapsed_seconds,
        error=error,
    )
    # deque(maxlen=...) evicts the oldest record once the cap is hit.
    with _lock:
        _calls.append(record)
    if error:
        logger.warning(
            "groq_call_failed agent=%r candidate=%r elapsed_seconds=%.3f error=%r",
            record.agent,
            record.candidate,
            record.elapsed_seconds,
            error,
        )
    else:
        logger.info(
            "groq_call agent=%r candidate=%r tokens_in=%d tokens_out=%d elapsed_seconds=%.3f",
            record.agent,
            record.candidate,
            record.tokens_in,
            record.tokens_out,
            record.elapsed_seconds,
        )
    return record


def calls_for_candidate(candidate: str) -> list[GroqCallRecord]:
    """Returns copies of the records attributed to one candidate label."""
    with _lock:
        return [c for c in _calls if c.candidate == candidate]


def session_summary() -> dict:
    """Aggregate across the retained calls: totals + per candidate.
    Drives the UI's session-wide "Session total (measured)"
    cost/latency line. Failed calls are included (zero tokens, their
    wall time still counts). The store is capped at MAX_CALL_RECORDS,
    so after the cap the totals reflect the most recent window, not the
    full session history (see module docstring)."""
    with _lock:
        records = list(_calls)
    total_tokens = sum(r.tokens_total for r in records)
    total_seconds = sum(r.elapsed_seconds for r in records)
    per_candidate: dict[str, dict] = {}
    for r in records:
        bucket = per_candidate.setdefault(
            r.candidate, {"calls": 0, "tokens": 0, "seconds": 0.0}
        )
        bucket["calls"] += 1
        bucket["tokens"] += r.tokens_total
        bucket["seconds"] += r.elapsed_seconds
    return {
        "calls": len(records),
        "tokens": total_tokens,
        "seconds": total_seconds,
        "per_candidate": per_candidate,
    }


def reset() -> None:
    """Clears the session store — used for test isolation, never called
    from app code (session stats should accumulate for the app's life)."""
    global _calls
    with _lock:
        _calls = deque(maxlen=MAX_CALL_RECORDS)


class timed_groq_call:
    """Context manager wrapping a Groq API call: measures wall time and
    records tokens/latency once the response is in hand. If the body
    raises (network error, rate limit, 4xx/5xx), the failure is recorded
    with zero tokens and the error message — so failed calls are visible
    in the observability store and the cost/latency line — and the
    exception is re-raised unchanged. Usage:

        with timed_groq_call("Agent 2 — Skill Verification") as t:
            response = client.chat.completions.create(...)
        t.record(tokens_in, tokens_out)
    """

    def __init__(self, agent: str):
        self.agent = agent
        self._start: float | None = None
        self._recorded = False

    def __enter__(self):
        self._start = time.monotonic()
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None and not self._recorded:
            elapsed = time.monotonic() - self._start
            # str(exc) is empty for some exceptions (e.g. a bare
            # KeyboardInterrupt); fall back to the class name so the
            # failed record is never mistaken for a success.
            error = str(exc) or type(exc).__name__
            record_groq_call(self.agent, 0, 0, elapsed, error=error)
        return False  # never swallow exceptions

    def record(self, tokens_in: int, tokens_out: int) -> GroqCallRecord:
        self._recorded = True
        elapsed = time.monotonic() - self._start
        return record_groq_call(self.agent, tokens_in, tokens_out, elapsed)
