"""Health and readiness probes for deployment hardening.

Provides lightweight health-check functions that can be wired into
Gradio's startup or called by external orchestrators (Docker
healthcheck, Kubernetes probes, etc.).

``/health`` (liveness):
    Process is alive.  Always returns True.

``/ready`` (readiness):
    Configuration is valid, database reachable (if configured), and
    required components are initialized.  Returns False when the app
    is not ready to serve requests.
"""

from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)

_start_time = time.monotonic()


def liveness() -> bool:
    """Liveness probe: the process is alive and the import tree loaded."""
    return True


def readiness() -> dict:
    """Readiness probe: configuration valid + components reachable.

    Returns a dict with:
        - "ready": bool
        - "checks": dict[str, bool]  (per-component status)
        - "uptime_seconds": float

    Does NOT expose sensitive information (no API keys, no DB contents).
    """
    checks: dict[str, bool] = {}

    # 1. Configuration loaded
    try:
        from .config import settings
        checks["config"] = True
    except Exception:
        logger.exception("Config failed to load during readiness check")
        checks["config"] = False

    # 2. Database reachable (if configured)
    db_url = None
    try:
        from .persistence.database import DATABASE_URL
        db_url = DATABASE_URL
        if db_url and db_url.startswith("sqlite"):
            # Quick SQLite check: open the file and run a pragma
            import sqlite3 as _sqlite3
            # Extract path from URL
            path = db_url.replace("sqlite:///", "").replace("sqlite://", "")
            _conn = _sqlite3.connect(path, timeout=2)
            _conn.execute("SELECT 1")
            _conn.close()
            checks["database"] = True
        else:
            # Non-SQLite: assume reachable if config loaded
            checks["database"] = True
    except Exception:  # noqa: BLE001 — health check must not crash
        logger.warning("Database readiness check failed: %s", db_url)
        checks["database"] = False

    # 3. Qdrant accessible
    try:
        from .retrieval import get_qdrant
        client = get_qdrant()
        client.get_collections()  # verify Qdrant is reachable
        checks["qdrant"] = True
    except Exception:  # noqa: BLE001 — health check must not crash
        logger.warning("Qdrant readiness check failed")
        checks["qdrant"] = False

    # 4. Groq configured (informational — not a hard failure for demo mode)
    try:
        from .config import settings
        checks["groq_configured"] = settings.groq_configured
    except Exception:  # noqa: BLE001 — health check must not crash
        checks["groq_configured"] = False

    all_ok = all(v for k, v in checks.items() if k != "groq_configured")
    uptime = time.monotonic() - _start_time

    return {
        "ready": all_ok,
        "checks": checks,
        "uptime_seconds": round(uptime, 1),
    }
