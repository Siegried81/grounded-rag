"""Sliding-window rate limit shared by the API and the Streamlit app.

Both front ends spend the same LLM keys, so both cap asks per client with the
same rule (`config.ASK_RATE_LIMIT_PER_MINUTE`). The caller owns the store and
the lock: the API keeps them at module level, Streamlit in a cached resource
that all sessions of the process share.
"""

from __future__ import annotations

from collections import deque

WINDOW_S = 60.0


def allow(hits: dict[str, deque], key: str, limit: int, now: float) -> bool:
    """Record an ask by `key` at `now` and return True, or return False once `limit` is reached.

    A rejected ask is not counted. Idle keys are dropped whenever a new one
    arrives, so the store holds only the last minute's callers. `limit` <= 0
    means no limit. Not thread-safe: the caller holds its lock around it.
    """
    if limit <= 0:
        return True
    if key not in hits:
        for stale in [k for k, v in hits.items() if not v or now - v[-1] >= WINDOW_S]:
            del hits[stale]
    q = hits.setdefault(key, deque())
    while q and now - q[0] >= WINDOW_S:
        q.popleft()
    if len(q) >= limit:
        return False
    q.append(now)
    return True
