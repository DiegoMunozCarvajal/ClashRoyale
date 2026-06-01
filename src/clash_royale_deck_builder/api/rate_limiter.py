"""Rate limiter for Clash Royale API calls."""

import time
from collections import deque
from threading import Lock


class RateLimiter:
    """Token-bucket rate limiter for API requests.

    The CR API has undocumented rate limits (likely ~300 req/min).
    Conservative default: 60 req/min (1/sec) to be safe.
    """

    def __init__(self, max_requests: int = 60, per_seconds: float = 60.0):
        self.max_requests = max_requests
        self.per_seconds = per_seconds
        self._timestamps: deque[float] = deque()
        self._lock = Lock()

    def wait(self):
        """Block until a request can be made."""
        with self._lock:
            now = time.monotonic()

            # Remove timestamps outside the window
            window_start = now - self.per_seconds
            while self._timestamps and self._timestamps[0] < window_start:
                self._timestamps.popleft()

            if len(self._timestamps) >= self.max_requests:
                # Wait until the oldest request falls out of the window
                sleep_time = self._timestamps[0] - window_start + 0.1
                if sleep_time > 0:
                    time.sleep(sleep_time)
                # Recalculate
                now = time.monotonic()
                window_start = now - self.per_seconds
                while self._timestamps and self._timestamps[0] < window_start:
                    self._timestamps.popleft()

            self._timestamps.append(now)

    @property
    def remaining(self) -> int:
        with self._lock:
            now = time.monotonic()
            window_start = now - self.per_seconds
            while self._timestamps and self._timestamps[0] < window_start:
                self._timestamps.popleft()
            return max(0, self.max_requests - len(self._timestamps))
