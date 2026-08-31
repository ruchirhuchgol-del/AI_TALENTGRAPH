"""Exponential-backoff retry for transient Groq API failures.

Only retries errors that have a real chance of succeeding on a retry:
rate limits, connection errors, timeouts, and 5xx server errors. Never
retries AuthenticationError, BadRequestError, PermissionDeniedError, or
any other 4xx — those mean "this request is wrong," and retrying just
delays surfacing a real config/prompt bug behind a pointless wait.

Each retry re-runs the *whole* wrapped function, not just the raw SDK
call. In practice the wrapped functions (`_groq_json_call` in
parsing.py, `_chat_json`/`_chat_text` in agents.py) each make one call
inside a `timed_groq_call` block, so every attempt — including failed
ones — gets its own observability record. A retried call's cost in
wall time and failed-attempt count is visible in the cost/latency line,
never hidden.
"""

import logging
import random
import time
from functools import wraps

import groq

from .schemas import GroqTransientError

logger = logging.getLogger(__name__)

RETRYABLE_EXCEPTIONS = (
    groq.RateLimitError,
    groq.APIConnectionError,
    groq.APITimeoutError,
    groq.InternalServerError,
)

# Indirection so tests can swap in a no-op and run instantly instead of
# actually sleeping through exponential backoff.
_sleep = time.sleep


def retry_groq_call(max_attempts: int = 4, base_delay: float = 1.0, max_delay: float = 20.0):
    """Decorator: retries the wrapped function on RETRYABLE_EXCEPTIONS
    with exponential backoff and full jitter (delay is drawn uniformly
    from [0, min(max_delay, base_delay * 2**attempt)], the standard
    approach for avoiding synchronized retry storms across callers).

    Raises GroqTransientError (wrapping the last underlying exception)
    once max_attempts is exhausted, so callers/UI catch one typed
    exception instead of needing to know every groq.* exception class.
    Any exception not in RETRYABLE_EXCEPTIONS propagates immediately on
    the first attempt, unwrapped, with no delay and no retry — it's not
    a transient-failure case.
    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exc: Exception | None = None
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except RETRYABLE_EXCEPTIONS as e:
                    last_exc = e
                    if attempt == max_attempts - 1:
                        break
                    delay = random.uniform(0, min(max_delay, base_delay * (2**attempt)))
                    logger.warning(
                        "groq_call_retry attempt=%d/%d error_type=%s delay_seconds=%.2f",
                        attempt + 1,
                        max_attempts,
                        type(e).__name__,
                        delay,
                    )
                    _sleep(delay)
            assert last_exc is not None  # loop always sets it before breaking
            raise GroqTransientError(
                f"Groq call failed after {max_attempts} attempt(s): "
                f"{type(last_exc).__name__}: {last_exc}"
            ) from last_exc

        return wrapper

    return decorator
