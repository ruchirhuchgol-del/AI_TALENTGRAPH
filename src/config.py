"""Centralized configuration. No secrets, no fake defaults — a missing
GROQ_API_KEY is a config fact surfaced to callers, never silently patched
over with demo data."""

import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv is a convenience, not a hard dependency


EXECUTION_MODE_LIVE = "live"
EXECUTION_MODE_DEMO = "demo"
VALID_EXECUTION_MODES = frozenset({EXECUTION_MODE_LIVE, EXECUTION_MODE_DEMO})


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None
    groq_model: str
    embedding_model: str
    hybrid_alpha: float
    groq_temperature: float
    max_parse_retries: int
    qdrant_collection: str
    qdrant_path: str
    batch_concurrency: int
    groq_retry_attempts: int
    groq_retry_base_delay: float
    execution_mode: str = EXECUTION_MODE_LIVE
    # P5.4 Reliability: pipeline execution budget
    pipeline_timeout_seconds: float = 120.0
    agent_timeout_seconds: float = 30.0
    # Optional (username, password) pair gating the Gradio UI. None = no
    # gate. Only meaningful when the app is reachable beyond localhost —
    # see README's deployment notes.
    app_auth: tuple[str, str] | None = None

    @property
    def groq_configured(self) -> bool:
        return bool(self.groq_api_key)

    @property
    def demo_mode(self) -> bool:
        """True when running in DEMO mode — deterministic fixtures, no Groq."""
        return self.execution_mode == EXECUTION_MODE_DEMO


def _env_float(
    name: str,
    default: float,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    """Reads a float env var with a default; warns loudly on a
    malformed or out-of-range value instead of failing silently (review
    finding M4 — a silently ignored misconfiguration is invisible)."""
    raw = os.environ.get(name, "")
    if raw == "":
        return default  # env var not set — use default silently
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "env %s=%r is not a number — using default %s", name, raw, default
        )
        return default
    if (min_value is not None and value < min_value) or (
        max_value is not None and value > max_value
    ):
        logger.warning(
            "env %s=%r is out of range [%s, %s] — using default %s",
            name,
            raw,
            min_value,
            max_value,
            default,
        )
        return default
    return value


def _env_int(
    name: str, default: int, min_value: int | None = None, max_value: int | None = None
) -> int:
    """Reads an int env var with a default; warns loudly when the value
    is malformed (falls back to the default) or out of range (clamped to
    the nearest bound) instead of failing silently (review finding
    M4). Clamping keeps the existing semantics — e.g. BATCH_CONCURRENCY=0
    was historically clamped to 1, and that behavior is pinned by a
    test."""
    raw = os.environ.get(name, "")
    if raw == "":
        return default  # env var not set — use default silently
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "env %s=%r is not an integer — using default %s", name, raw, default
        )
        return default
    original = value
    if min_value is not None:
        value = max(min_value, value)
    if max_value is not None:
        value = min(max_value, value)
    if value != original:
        logger.warning(
            "env %s=%r is out of range — clamped to %s", name, raw, value
        )
    return value


def load_settings() -> Settings:
    # Default 0.0 = graph-adjacency only. The 2026-08-16 HYBRID_ALPHA
    # sweep (scripts/alpha_sweep.py) on the 24x11 eval set measured
    # Spearman bottoming out around alpha=0.2 (0.773) then rising to its
    # best at alpha=0.4 (0.793 vs 0.789 graph-only) — cosine now adds a
    # small positive signal since the set gained described-skills
    # profiles, but the gain is still within noise of the keyword
    # baseline, so cosine stays opt-in via HYBRID_ALPHA where semantic
    # text similarity matters more than this eval set suggests.
    alpha = _env_float("HYBRID_ALPHA", 0.0, min_value=0.0, max_value=1.0)
    temperature = _env_float(
        "GROQ_TEMPERATURE", 0.0, min_value=0.0, max_value=2.0
    )
    max_retries = _env_int("MAX_PARSE_RETRIES", 2, min_value=0)
    batch_concurrency = _env_int("BATCH_CONCURRENCY", 4, min_value=1)

    # Rate-limit/transient-error retry tuning. Defaults: up to 4 attempts
    # total (1 original + 3 retries), starting at a 1s base delay with
    # full jitter and exponential growth (capped at 20s per attempt in
    # src/retry.py) — reasonable against Groq's free-tier rate limits
    # without making a single stuck request hang for minutes.
    groq_retry_attempts = _env_int("GROQ_RETRY_ATTEMPTS", 4, min_value=1)
    groq_retry_base_delay = _env_float("GROQ_RETRY_BASE_DELAY", 1.0, min_value=0.0)

    # Execution mode: "live" (requires Groq API key) or "demo"
    # (deterministic fixtures, no Groq required).
    exec_mode_raw = os.environ.get("EXECUTION_MODE", "live").strip().lower()
    if exec_mode_raw not in VALID_EXECUTION_MODES:
        logger.warning(
            "EXECUTION_MODE=%r is not valid — falling back to 'live'. "
            "Valid modes: %s",
            exec_mode_raw,
            ", ".join(sorted(VALID_EXECUTION_MODES)),
        )
        exec_mode_raw = EXECUTION_MODE_LIVE

    # Optional UI auth gate, format "user:password". A malformed value is
    # ignored with a loud warning rather than silently assumed to protect
    # the app — the gate only helps if it's actually configured.
    app_auth: tuple[str, str] | None = None
    auth_raw = os.environ.get("APP_AUTH", "").strip()
    if auth_raw:
        if ":" in auth_raw:
            user, _, password = auth_raw.partition(":")
            if user.strip() and password:
                app_auth = (user.strip(), password)
            else:
                logger.warning(
                    "APP_AUTH set but has empty username or password — ignoring it, "
                    "the UI will have NO auth gate."
                )
        else:
            logger.warning(
                "APP_AUTH must be 'user:password', got %r — ignoring it, the UI "
                "will have NO auth gate.",
                auth_raw,
            )

    pipeline_timeout = _env_float("PIPELINE_TIMEOUT_SECONDS", 120.0, min_value=1.0)
    agent_timeout = _env_float("AGENT_TIMEOUT_SECONDS", 30.0, min_value=1.0)

    return Settings(
        groq_api_key=os.environ.get("GROQ_API_KEY") or None,
        groq_model=os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
        embedding_model=os.environ.get(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        hybrid_alpha=alpha,
        groq_temperature=temperature,
        max_parse_retries=max_retries,
        qdrant_collection=os.environ.get("QDRANT_COLLECTION", "candidates"),
        qdrant_path=os.environ.get("QDRANT_PATH", "./qdrant_data"),
        batch_concurrency=batch_concurrency,
        groq_retry_attempts=groq_retry_attempts,
        groq_retry_base_delay=groq_retry_base_delay,
        execution_mode=exec_mode_raw,
        pipeline_timeout_seconds=pipeline_timeout,
        agent_timeout_seconds=agent_timeout,
        app_auth=app_auth,
    )


settings = load_settings()
