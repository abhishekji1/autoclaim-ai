"""Abuse protection for the public demo: per-IP sliding-window rate limit (in memory, single process)."""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


def client_ip(headers: dict | None, fallback: str | None = None) -> str:
    """Right-most X-Forwarded-For hop: the address the trusted front proxy saw (HF Spaces run behind one).

    Earlier hops are set by the client and can be spoofed, so they are ignored.
    """
    if headers:
        fwd = headers.get("x-forwarded-for") or headers.get("X-Forwarded-For")
        if fwd:
            hops = [h.strip() for h in fwd.split(",") if h.strip()]
            if hops:
                return hops[-1]
    return fallback or "unknown"


class RateLimitExceeded(Exception):
    pass


class RateLimiter:
    """At most `limit` hits per `window` seconds per key."""

    def __init__(self, limit: int, window: float = 3600.0):
        self.limit, self.window = limit, window
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, what: str = "requests") -> None:
        if self.limit <= 0:
            return
        now = time.time()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                retry_min = int((self.window - (now - q[0])) // 60) + 1
                raise RateLimitExceeded(
                    f"Rate limit: max {self.limit} {what} per {int(self.window // 60)} min. Try again in {retry_min} min."
                )
            q.append(now)
            if len(self._hits) > 10_000:
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] > self.window]:
                    del self._hits[k]
