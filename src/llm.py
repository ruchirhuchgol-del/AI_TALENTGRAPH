"""Shared Groq client acquisition and lifecycle management.

Decouples client creation from document parsing so downstream agents
and pipeline steps can obtain a thread-safe Groq client without cross-importing
parsing logic.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from .config import settings
from .schemas import GroqNotConfiguredError

if TYPE_CHECKING:
    from groq import Groq

_groq_client: Groq | None = None
_groq_client_lock = threading.Lock()


def get_groq_client() -> Groq:
    """Returns the singleton Groq client instance, constructing it lazily
    under a lock on first call.

    Raises GroqNotConfiguredError if GROQ_API_KEY is not set in settings.
    """
    global _groq_client
    if _groq_client is not None:
        return _groq_client
    with _groq_client_lock:
        # Double-checked locking — batch mode calls this from several
        # worker threads; an unlocked init would build N clients.
        if _groq_client is not None:
            return _groq_client
        if not settings.groq_configured:
            raise GroqNotConfiguredError(
                "GROQ_API_KEY is not set. Get a free key at console.groq.com "
                "and export it as an environment variable to run live parsing."
            )
        from groq import Groq

        _groq_client = Groq(
            api_key=settings.groq_api_key,
            timeout=settings.agent_timeout_seconds,
        )
    return _groq_client
