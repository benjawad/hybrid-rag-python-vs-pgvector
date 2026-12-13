"""Weighted Reciprocal Rank Fusion, shared by both backends and by offline tuning.

PostgreSQL computes the same formula in SQL (see pg_backend.HYBRID_SQL); the
``hrag systems`` step checks that both give identical rankings.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def rrf(
    channels: Mapping[str, Sequence[str]],
    weights: Mapping[str, float],
    k: int = 60,
    depth: int | None = None,
) -> list[tuple[str, float]]:
    """Fuse ranked id lists. ``channels[c][i]`` has rank ``i + 1`` in channel ``c``.

    Ties are broken by id so that the result is deterministic (PostgreSQL uses
    the same ``ORDER BY score DESC, id``).
    """
    scores: dict[str, float] = {}
    for name, ids in channels.items():
        w = float(weights.get(name, 0.0))
        if w == 0.0:
            continue
        for rank, pid in enumerate(ids, start=1):
            scores[pid] = scores.get(pid, 0.0) + w / (k + rank)
    fused = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return fused[:depth] if depth else fused
