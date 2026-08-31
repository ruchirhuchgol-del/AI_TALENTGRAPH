"""SQLAlchemy engine, session factory, and declarative base.

Provides the database connectivity layer for evaluation persistence.
Default backend is SQLite with WAL mode for local development and
Docker deployment. PostgreSQL is supported via DATABASE_URL env var.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

logger = logging.getLogger(__name__)

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./talentgraph.db")


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""
    pass


def _get_engine(url: str | None = None):
    """Create a SQLAlchemy engine.

    For SQLite: enables WAL mode and foreign key enforcement.
    For PostgreSQL: no special pragmas needed.
    """
    db_url = url or DATABASE_URL
    is_sqlite = db_url.startswith("sqlite")

    engine = create_engine(
        db_url,
        echo=False,
        # SQLite: check_same_thread=False allows the session to be used
        # across the ThreadPoolExecutor batch workers. The actual write
        # serialization is handled by SQLite's WAL mode + the single
        # session factory pattern (writes are fast enough at this scale
        # that contention is negligible).
        connect_args={"check_same_thread": False} if is_sqlite else {},
        pool_pre_ping=True,
    )

    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_conn, _connection_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


# Lazy-initialized engine and session factory.  Calling get_engine() /
# get_session_factory() on first use avoids pulling in SQLAlchemy when the
# persistence layer is not configured (evaluation_store=None).
_engine = None
_session_factory = None


def get_engine(url: str | None = None):
    """Returns the singleton engine, creating it on first call."""
    global _engine
    if _engine is None:
        _engine = _get_engine(url)
    return _engine


def get_session_factory(url: str | None = None):
    """Returns the singleton sessionmaker, creating it on first call."""
    global _session_factory
    if _session_factory is None:
        engine = get_engine(url)
        _session_factory = sessionmaker(bind=engine, class_=Session, expire_on_commit=False)
    return _session_factory


def init_db(url: str | None = None) -> None:
    """Creates all tables if they don't exist.  Idempotent."""
    engine = get_engine(url)
    Base.metadata.create_all(engine)
    logger.info("Database initialized at %s", url or DATABASE_URL)


def get_session(url: str | None = None) -> Generator[Session, None, None]:
    """Yields a database session, committing on success, rolling back on error."""
    factory = get_session_factory(url)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reset_engine() -> None:
    """Drops the cached engine — used for test isolation."""
    global _engine, _session_factory
    _engine = None
    _session_factory = None
