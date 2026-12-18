"""In-memory sliding-window rate limiter (demo-grade, single process).

Authenticated requests are keyed by a hash of the API key; unauthenticated
requests (and failed auth attempts) are keyed by client IP.
"""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after: int
    reset: int


class SlidingWindowRateLimiter:
    def __init__(self, window_seconds: int = 60) -> None:
        self.window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, now: float | None = None) -> RateLimitResult:
        now = time.monotonic() if now is None else now
        with self._lock:
            hits = self._hits[key]
            cutoff = now - self.window
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= limit:
                retry = max(1, math.ceil(hits[0] + self.window - now))
                return RateLimitResult(False, limit, 0, retry, retry)
            hits.append(now)
            reset = math.ceil(hits[0] + self.window - now)
            return RateLimitResult(True, limit, limit - len(hits), 0, reset)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
