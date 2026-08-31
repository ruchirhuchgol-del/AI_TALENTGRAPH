"""Local embeddings + on-disk Qdrant + the hybrid match-score formula.

Unlike the original prototype, the vector index here is actually read
back (via upsert + the cosine term of the hybrid score) rather than being
write-only set dressing. Qdrant persists to `settings.qdrant_path` (a
local directory, default `./qdrant_data`) so indexed candidates survive
process restarts — zero-cost and local-only for storage (the privacy
claim covers the vector store, not the LLM agent chain, which transmits
resume text to Groq).

Batch mode evaluates candidates concurrently, so all Qdrant client
access is serialized through `_qdrant_lock`: the local on-disk client is
not documented as thread-safe, and two threads upserting simultaneously
would race on the store.

The auto-increment candidate-ID counter is **store-backed**: the next ID
lives in a single meta point (`_meta` collection, id 0) inside the same
Qdrant store, so it survives restarts without re-deriving from the
candidate set and stays monotonic even if a candidate point is deleted.
Multi-writer safety: within a process, the read-bump-write runs under
`_qdrant_lock`; across processes, the on-disk local store is already
single-writer (QdrantLocal takes an exclusive file lock — a second
process fails loudly at open rather than silently sharing the store), so
two app instances can't race the counter. Qdrant server-mode
multi-writer is out of scope for this local-first app.

The job-description embedding is cached per distinct JD text (bounded,
double-checked lock) so a batch of N candidates against one JD embeds
the JD once, not N times — candidate-text embeddings stay uncached and
fully parallel. `scripts/alpha_sweep.py` already demonstrated the
embed-once-reuse-everywhere pattern; this makes the runtime path do the
same.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from .config import settings
from .schemas import ExtractedResume, HybridScore, SimilarCandidate
from .skills_graph import graph_adjacency_score

if TYPE_CHECKING:
    # Imported only for the return annotation — the real import happens
    # lazily inside get_embedder() so a cold module import never pulls in
    # sentence-transformers (~torch) before it's actually needed.
    from sentence_transformers import SentenceTransformer

_embedder: SentenceTransformer | None = None
_embedder_lock = threading.Lock()
_qdrant_client: QdrantClient | None = None
_qdrant_lock = threading.Lock()

# The auto-increment counter lives in this dedicated collection as a
# single point (META_POINT_ID) whose payload is {"next_candidate_id": N}.
# Keeping it in a separate collection (not the candidates collection)
# means candidate IDs can never collide with it, and the meta point
# never shows up in similar-candidate queries.
META_COLLECTION = "_meta"
META_POINT_ID = 0


def _max_existing_point_id() -> int:
    """Highest numeric point ID currently persisted in the candidates
    collection (0 when empty). Scrolls ids only — no payloads, no vectors
    — so it's cheap at this project's scale. Non-integer point IDs (never
    written by this codebase, which only assigns ints) are skipped so
    they can't poison the seed. Only used to seed the store-backed
    counter on first use of a store (or a legacy store from before the
    counter lived in Qdrant)."""
    client = get_qdrant()
    max_id = 0
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=settings.qdrant_collection,
            limit=100,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        for point in points:
            if isinstance(point.id, int):
                max_id = max(max_id, point.id)
        if offset is None:
            return max_id


def _next_candidate_id() -> int:
    """Returns the next unique candidate point ID.

    The counter is stored in Qdrant itself (a single meta point holding
    the next ID), so it survives process restarts without re-deriving
    from the candidate set, and stays monotonic even if a candidate point
    is ever deleted — a max+1 re-derivation would reuse a freed ID, which
    would silently repoint a previously-assigned ID at a new candidate.
    On first use of a store (or a legacy store from before this change)
    it seeds from the highest persisted candidate ID + 1.

    Must be called while holding `_qdrant_lock`: the read-bump-write of
    the meta point must be atomic across batch workers. Cross-process
    safety is provided by the local store's exclusive file lock (see
    module docstring) — a second writer can't open the same path.
    """
    client = get_qdrant()
    points = client.retrieve(
        collection_name=META_COLLECTION, ids=[META_POINT_ID], with_vectors=False
    )
    if points and isinstance(points[0].payload.get("next_candidate_id"), int):
        next_id = points[0].payload["next_candidate_id"]
    else:
        # Fresh store (or a legacy store from before the counter lived in
        # Qdrant): seed from the highest persisted candidate ID.
        next_id = _max_existing_point_id() + 1
    client.upsert(
        collection_name=META_COLLECTION,
        points=[
            PointStruct(
                id=META_POINT_ID,
                vector=[0.0],
                payload={"next_candidate_id": next_id + 1},
            )
        ],
    )
    return next_id


def reset_candidate_id_counter() -> None:
    """Deletes the stored counter so the next call re-seeds from the
    on-disk store (an empty store ⇒ IDs start at 1 again) — used for test
    isolation, which always pairs this with a fresh QDRANT_PATH. No-op
    when no client is open yet (a fresh store seeds from 1 anyway)."""
    if _qdrant_client is None:
        return
    with _qdrant_lock:
        _qdrant_client.delete(
            collection_name=META_COLLECTION, points_selector=[META_POINT_ID]
        )


EMBEDDING_DIM = 384


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        # Double-checked locking: the embedder is first touched by the
        # batch path, which runs workers concurrently — an unlocked init
        # would let every worker construct (and download) its own copy on
        # the first batch run.
        with _embedder_lock:
            if _embedder is None:
                from sentence_transformers import SentenceTransformer

                _embedder = SentenceTransformer(settings.embedding_model)
    return _embedder


def get_qdrant() -> QdrantClient:
    """Returns the persistent on-disk Qdrant client, creating the
    collection if it doesn't exist yet. `settings.qdrant_path` is a local
    directory (default `./qdrant_data`), so candidates indexed in a
    previous run are still queryable after a restart."""
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(path=settings.qdrant_path)
        existing = [c.name for c in _qdrant_client.get_collections().collections]
        if settings.qdrant_collection not in existing:
            _qdrant_client.create_collection(
                collection_name=settings.qdrant_collection,
                vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
            )
        if META_COLLECTION not in existing:
            # size=1 is a placeholder — the meta point's vector is never
            # queried, only its payload is read.
            _qdrant_client.create_collection(
                collection_name=META_COLLECTION,
                vectors_config=VectorParams(size=1, distance=Distance.DOT),
            )
    return _qdrant_client


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _build_candidate_embedding_text(candidate: ExtractedResume) -> str:
    """Builds the text the candidate is embedded from: skills plus
    verifiable metrics, years of experience, and education. This gives the
    candidate vector comparable semantic richness to the full-prose JD
    embedding it is scored against, instead of the old skills-only string
    that systematically deflated the cosine term. Falls back to the
    candidate's name so an empty profile still yields a non-empty
    embedding input."""
    parts = [
        " ".join(candidate.skills),
        " ".join(candidate.verifiable_metrics),
        f"{candidate.years_experience} years experience"
        if candidate.years_experience > 0
        else "",
        candidate.education,
    ]
    text = " ".join(part for part in parts if part and part.strip())
    return text or candidate.candidate_name


# Bounded cache of JD embeddings keyed by the exact JD text. A batch of N
# candidates against one JD must embed the JD once, not N times (the old
# code called embedder.encode(job_description) per candidate). The cache
# is small and FIFO-evicted because JDs are arbitrary user input — only
# the currently-hot JD(s) need to stay resident.
_JD_CACHE_MAX = 16
_jd_embed_cache: dict[str, np.ndarray] = {}
_jd_embed_lock = threading.Lock()


def _embed_job_description(job_description: str) -> np.ndarray:
    """Returns the embedding of a job description, cached per distinct
    text. Double-checked locking (same pattern as `get_embedder` and
    `get_groq_client`): on a cold cache exactly one encode runs, and the
    batch workers that arrive concurrently block on the lock, find the
    fresh entry, and reuse it — no stampede of N identical encodes.
    Candidate-text encodes are not cached and stay fully parallel."""
    cached = _jd_embed_cache.get(job_description)
    if cached is not None:
        return cached
    with _jd_embed_lock:
        cached = _jd_embed_cache.get(job_description)
        if cached is None:
            cached = get_embedder().encode(job_description)
            _jd_embed_cache[job_description] = cached
            if len(_jd_embed_cache) > _JD_CACHE_MAX:
                # FIFO eviction of the oldest-inserted entry.
                _jd_embed_cache.pop(next(iter(_jd_embed_cache)))
        return cached


def reset_jd_embed_cache() -> None:
    """Clears the JD-embedding cache — used for test isolation, so a test
    that asserts encode call counts starts from a cold cache."""
    global _jd_embed_cache
    with _jd_embed_lock:
        _jd_embed_cache = {}


def compute_hybrid_score(
    candidate: ExtractedResume,
    job_description: str,
    target_skills: list[str],
    alpha: float | None = None,
) -> tuple[HybridScore, np.ndarray]:
    """Match Score = alpha * cosine_similarity(candidate, JD)
                    + (1 - alpha) * graph_adjacency_score(candidate, target_skills)

    Returns the score breakdown plus the candidate's embedding vector, so
    callers can upsert it into Qdrant for later similarity search.
    """
    alpha = settings.hybrid_alpha if alpha is None else alpha
    embedder = get_embedder()

    candidate_text = _build_candidate_embedding_text(candidate)
    cand_vec = embedder.encode(candidate_text)
    jd_vec = _embed_job_description(job_description)

    cos_sim = cosine_similarity(cand_vec, jd_vec)
    adj_score, inferred = graph_adjacency_score(candidate.skills, target_skills)
    hybrid = alpha * cos_sim + (1 - alpha) * adj_score

    score = HybridScore(
        cosine_similarity=round(cos_sim, 4),
        graph_adjacency_score=round(adj_score, 4),
        hybrid_score=round(hybrid, 4),
        inferred_matches=inferred,
    )
    return score, cand_vec


def upsert_candidate(
    vector: np.ndarray, candidate: ExtractedResume, point_id: int | None = None
) -> int:
    """Upserts a candidate embedding into Qdrant and returns the point ID
    used. When point_id is None, an auto-incrementing ID is assigned so
    batch uploads never overwrite each other's points. Serialized through
    `_qdrant_lock` because the local on-disk client is not thread-safe —
    the ID counter (which may seed itself by reading the store) is
    advanced under the same lock."""
    with _qdrant_lock:
        if point_id is None:
            point_id = _next_candidate_id()
        client = get_qdrant()
        client.upsert(
            collection_name=settings.qdrant_collection,
            points=[PointStruct(id=point_id, vector=vector.tolist(), payload=candidate.model_dump())],
        )
    return point_id


def search_similar_candidates(vector: np.ndarray, limit: int = 5):
    """Reads the vector index back — the step the original prototype never
    actually performed. Serialized through `_qdrant_lock` for the same
    thread-safety reason as upsert."""
    with _qdrant_lock:
        client = get_qdrant()
        return client.query_points(
            collection_name=settings.qdrant_collection, query=vector.tolist(), limit=limit
        ).points


def reset_qdrant_client() -> None:
    """Drops the cached client so the next call to `get_qdrant()` reopens
    the on-disk store at `settings.qdrant_path` — used for test isolation
    (tests point `settings.qdrant_path` at a fresh temp directory)."""
    global _qdrant_client
    _qdrant_client = None


def similar_candidates_summary(
    vector: np.ndarray, limit: int = 5
) -> list[SimilarCandidate]:
    """Queries the vector index for the candidates already upserted this
    session that are most similar to `vector`, and returns validated
    `SimilarCandidate` summaries. This makes the vector store
    load-bearing — reads it back instead of only writing to it. Points
    without a payload (never written by this codebase, which always
    stores `candidate.model_dump()`) are skipped rather than surfaced as
    fabricated candidates."""
    results: list[SimilarCandidate] = []
    for point in search_similar_candidates(vector, limit=limit):
        payload = point.payload
        if not payload or "candidate_name" not in payload:
            continue
        results.append(
            SimilarCandidate(
                candidate_name=payload["candidate_name"],
                similarity=max(-1.0, min(1.0, float(point.score))),
                years_experience=payload.get("years_experience", 0.0),
                skills=payload.get("skills", []),
            )
        )
    return results
