"""API authentication dependency (P6.1).

Provides a FastAPI dependency that validates API keys via
X-API-Key header or Authorization: Bearer <token>.

When no API_AUTH_SECRET is configured, authentication is disabled
(local development mode).
"""

from __future__ import annotations

import hmac
import logging
import os

from fastapi import Header, HTTPException, status

logger = logging.getLogger(__name__)

# Singleton: reads secret once at import time from environment.
_api_secret: str | None = None
_secret_loaded = False


def _get_secret() -> str | None:
    """Returns the configured API secret, loading from env on first call."""
    global _api_secret, _secret_loaded
    if not _secret_loaded:
        raw = os.environ.get("API_AUTH_SECRET", "").strip()
        _api_secret = raw if raw else None
        _secret_loaded = True
    return _api_secret


def _constant_time_compare(a: str, b: str) -> bool:
    """Constant-time string comparison to prevent timing attacks."""
    return hmac.compare_digest(a.encode(), b.encode())


def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None),
) -> str | None:
    """FastAPI dependency: validates the API key.

    Returns the validated key string on success.
    Raises 401 on missing/invalid credentials.
    Returns None when no secret is configured (auth disabled).
    """
    secret = _get_secret()
    if secret is None:
        # No auth configured — allow all requests
        return None

    # Extract token from X-API-Key or Authorization: Bearer <token>
    token = None
    if x_api_key:
        token = x_api_key
    elif authorization:
        parts = authorization.split()
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1]

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide X-API-Key header or Authorization: Bearer <token>.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not _constant_time_compare(token, secret):
        logger.warning("API auth failed: invalid credentials")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return token
