
"""Centralized API rate limiting and concurrency protection."""

import math
import time

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from typing import Callable, Iterator

from app import config


# ==========================================
# 1. Rate limiting decision
# ==========================================

@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    """Result of a rate limiting admission check."""

    allowed: bool
    retry_after_seconds: int = 0


# ==========================================
# 2. Concurrency limit exception
# ==========================================

class ConcurrencyLimitExceeded(RuntimeError):
    """Raised when concurrent execution capacity is exhausted."""


# ==========================================
# 3. Sliding window rate limiter
# ==========================================

class SlidingWindowRateLimiter:
    """Thread-safe, in-memory sliding window rate limiter."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:

        if (
            type(max_requests) is not int
            or not 1 <= max_requests <= 10000
        ):
            raise ValueError(
                "Maximum requests configuration is invalid."
            )

        if (
            type(window_seconds) is not int
            or not 1 <= window_seconds <= 3600
        ):
            raise ValueError(
                "Rate limit window configuration is invalid."
            )

        if not callable(clock):
            raise ValueError(
                "Rate limiter clock configuration is invalid."
            )

        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._clock = clock

        self._timestamps: deque[float] = deque()

        self._lock = Lock()

    def _remove_expired_requests(
        self,
        current_time: float,
    ) -> None:
        """Remove timestamps outside the active window."""

        cutoff = current_time - self._window_seconds

        while (
            self._timestamps
            and self._timestamps[0] <= cutoff
        ):
            self._timestamps.popleft()

    def check_and_record(self) -> RateLimitDecision:
        """Atomically check capacity and record an admitted request."""

        with self._lock:

            current_time = self._clock()

            self._remove_expired_requests(current_time)

            if len(self._timestamps) >= self._max_requests:

                oldest_timestamp = self._timestamps[0]

                remaining_seconds = (
                    self._window_seconds
                    - (current_time - oldest_timestamp)
                )

                retry_after = max(
                    1,
                    math.ceil(remaining_seconds),
                )

                return RateLimitDecision(
                    allowed=False,
                    retry_after_seconds=retry_after,
                )

            self._timestamps.append(current_time)

            return RateLimitDecision(
                allowed=True,
                retry_after_seconds=0,
            )

    @property
    def max_requests(self) -> int:
        """Return the configured request limit."""

        return self._max_requests

    @property
    def window_seconds(self) -> int:
        """Return the configured sliding window duration."""

        return self._window_seconds

    @property
    def request_count(self) -> int:
        """Return the number of requests in the active window."""

        with self._lock:

            current_time = self._clock()

            self._remove_expired_requests(current_time)

            return len(self._timestamps)


# ==========================================
# 4. Concurrent execution limiter
# ==========================================

class ConcurrencyLimiter:
    """Thread-safe, non-blocking execution capacity limiter."""

    def __init__(
        self,
        max_concurrent_requests: int,
    ) -> None:

        if (
            type(max_concurrent_requests) is not int
            or not 1 <= max_concurrent_requests <= 100
        ):
            raise ValueError(
                "Maximum concurrent requests configuration is invalid."
            )

        self._max_concurrent_requests = max_concurrent_requests

        self._active_requests = 0

        self._lock = Lock()

    @contextmanager
    def slot(self) -> Iterator[None]:
        """Reserve an execution slot and release it automatically."""

        with self._lock:

            if (
                self._active_requests
                >= self._max_concurrent_requests
            ):
                raise ConcurrencyLimitExceeded(
                    "Concurrent execution capacity is exhausted."
                )

            self._active_requests += 1

        try:

            yield

        finally:

            with self._lock:

                self._active_requests -= 1

    @property
    def max_concurrent_requests(self) -> int:
        """Return the configured concurrency limit."""

        return self._max_concurrent_requests

    @property
    def active_requests(self) -> int:
        """Return the current number of reserved execution slots."""

        with self._lock:

            return self._active_requests


# ==========================================
# 5. Centralized application limiter instances
# ==========================================

# Validate configuration before creating shared limiters.
# Invalid configuration must not silently disable protection.
config.validate_rate_limit_config()


# Shared authenticated API request quota.
api_rate_limiter = SlidingWindowRateLimiter(
    max_requests=config.API_RATE_LIMIT_REQUESTS,
    window_seconds=config.API_RATE_LIMIT_WINDOW_SECONDS,
)


# Shared concurrent LangGraph execution capacity.
api_concurrency_limiter = ConcurrencyLimiter(
    max_concurrent_requests=config.API_MAX_CONCURRENT_REQUESTS,
)
