"""
Permanent unit tests for sliding-window rate limiting.

Tests cover configuration validation, request admission,
quota enforcement, sliding-window expiration, Retry-After
calculation, instance isolation and thread safety.

All timing is simulated.
No external API calls are required.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from threading import Barrier

import pytest

from app import config

from app.rate_limiter import (
    RateLimitDecision,
    SlidingWindowRateLimiter,
    api_rate_limiter,
)


pytestmark = pytest.mark.unit


# ==========================================
# SECTION 1: Deterministic simulated clock
# ==========================================

class FakeClock:
    """Simulate monotonic time without real waiting."""

    def __init__(self, initial_time=100.0):

        self.current_time = float(initial_time)

    def __call__(self):

        return self.current_time

    def advance(self, seconds):

        self.current_time += seconds


@pytest.fixture
def clock():

    return FakeClock()


@pytest.fixture
def limiter(clock):

    return SlidingWindowRateLimiter(
        max_requests=3,
        window_seconds=60,
        clock=clock,
    )


# ==========================================
# SECTION 2: Rate limit decision
# ==========================================

def test_allowed_decision():

    decision = RateLimitDecision(
        allowed=True,
    )

    assert decision.allowed is True

    assert decision.retry_after_seconds == 0


def test_rejected_decision():

    decision = RateLimitDecision(
        allowed=False,
        retry_after_seconds=30,
    )

    assert decision.allowed is False

    assert decision.retry_after_seconds == 30


def test_decision_is_immutable():

    decision = RateLimitDecision(
        allowed=True,
    )

    with pytest.raises(FrozenInstanceError):

        decision.allowed = False


# ==========================================
# SECTION 3: Valid configuration
# ==========================================

@pytest.mark.parametrize(
    "max_requests,window_seconds",
    [
        (1, 1),
        (3, 60),
        (10, 60),
        (10000, 3600),
    ],
)
def test_valid_configuration(
    clock,
    max_requests,
    window_seconds,
):

    limiter = SlidingWindowRateLimiter(
        max_requests=max_requests,
        window_seconds=window_seconds,
        clock=clock,
    )

    assert limiter.max_requests == max_requests

    assert limiter.window_seconds == window_seconds

    assert limiter.request_count == 0


def test_default_clock():

    limiter = SlidingWindowRateLimiter(
        max_requests=1,
        window_seconds=60,
    )

    decision = limiter.check_and_record()

    assert decision.allowed is True


# ==========================================
# SECTION 4: Invalid request limits
# ==========================================

@pytest.mark.parametrize(
    "max_requests",
    [
        0,
        -1,
        10001,
        1.5,
        "10",
        True,
        False,
        None,
    ],
)
def test_invalid_max_requests(
    clock,
    max_requests,
):

    with pytest.raises(
        ValueError,
        match="Maximum requests configuration is invalid.",
    ):

        SlidingWindowRateLimiter(
            max_requests=max_requests,
            window_seconds=60,
            clock=clock,
        )


# ==========================================
# SECTION 5: Invalid window configuration
# ==========================================

@pytest.mark.parametrize(
    "window_seconds",
    [
        0,
        -1,
        3601,
        1.5,
        "60",
        True,
        False,
        None,
    ],
)
def test_invalid_window_seconds(
    clock,
    window_seconds,
):

    with pytest.raises(
        ValueError,
        match="Rate limit window configuration is invalid.",
    ):

        SlidingWindowRateLimiter(
            max_requests=3,
            window_seconds=window_seconds,
            clock=clock,
        )


# ==========================================
# SECTION 6: Invalid clock configuration
# ==========================================

@pytest.mark.parametrize(
    "invalid_clock",
    [
        None,
        123,
        "clock",
        True,
    ],
)
def test_invalid_clock(invalid_clock):

    with pytest.raises(
        ValueError,
        match="Rate limiter clock configuration is invalid.",
    ):

        SlidingWindowRateLimiter(
            max_requests=3,
            window_seconds=60,
            clock=invalid_clock,
        )


# ==========================================
# SECTION 7: Request admission
# ==========================================

def test_initial_request_count(limiter):

    assert limiter.request_count == 0


def test_first_request_allowed(limiter):

    decision = limiter.check_and_record()

    assert decision.allowed is True

    assert decision.retry_after_seconds == 0

    assert limiter.request_count == 1


def test_requests_allowed_until_capacity(limiter):

    for expected_count in range(1, 4):

        decision = limiter.check_and_record()

        assert decision.allowed is True

        assert decision.retry_after_seconds == 0

        assert limiter.request_count == expected_count


def test_request_rejected_at_capacity(limiter):

    for _ in range(3):

        assert limiter.check_and_record().allowed

    decision = limiter.check_and_record()

    assert decision.allowed is False

    assert decision.retry_after_seconds == 60

    assert limiter.request_count == 3


def test_rejected_requests_not_recorded(limiter):

    for _ in range(3):

        limiter.check_and_record()

    for _ in range(10):

        decision = limiter.check_and_record()

        assert decision.allowed is False

    assert limiter.request_count == 3


# ==========================================
# SECTION 8: Retry-After calculation
# ==========================================

@pytest.mark.parametrize(
    "elapsed,expected_retry",
    [
        (0, 60),
        (10, 50),
        (10.25, 50),
        (30, 30),
        (59, 1),
        (59.75, 1),
    ],
)
def test_retry_after_calculation(
    limiter,
    clock,
    elapsed,
    expected_retry,
):

    for _ in range(3):

        limiter.check_and_record()

    clock.advance(elapsed)

    decision = limiter.check_and_record()

    assert decision.allowed is False

    assert (
        decision.retry_after_seconds
        == expected_retry
    )


# ==========================================
# SECTION 9: Sliding-window expiration
# ==========================================

def test_requests_not_expired_before_boundary(
    limiter,
    clock,
):

    for _ in range(3):

        limiter.check_and_record()

    clock.advance(59.75)

    assert limiter.request_count == 3

    assert limiter.check_and_record().allowed is False


def test_requests_expire_at_exact_boundary(
    limiter,
    clock,
):

    for _ in range(3):

        limiter.check_and_record()

    clock.advance(60)

    assert limiter.request_count == 0


def test_capacity_recovers_after_expiration(
    limiter,
    clock,
):

    for _ in range(3):

        limiter.check_and_record()

    assert limiter.check_and_record().allowed is False

    clock.advance(60)

    decision = limiter.check_and_record()

    assert decision.allowed is True

    assert decision.retry_after_seconds == 0

    assert limiter.request_count == 1


def test_partial_window_expiration(
    limiter,
    clock,
):

    # First request at t=100.
    limiter.check_and_record()

    # Second request at t=110.
    clock.advance(10)

    limiter.check_and_record()

    # Third request at t=120.
    clock.advance(10)

    limiter.check_and_record()

    assert limiter.request_count == 3

    # At t=160, only the first request expires.
    clock.advance(40)

    assert limiter.request_count == 2

    decision = limiter.check_and_record()

    assert decision.allowed is True

    assert limiter.request_count == 3

    # Oldest remaining request expires at t=170.
    decision = limiter.check_and_record()

    assert decision.allowed is False

    assert decision.retry_after_seconds == 10


def test_multiple_expired_requests_removed(
    limiter,
    clock,
):

    limiter.check_and_record()

    clock.advance(5)

    limiter.check_and_record()

    clock.advance(5)

    limiter.check_and_record()

    clock.advance(55)

    assert limiter.request_count == 1


def test_long_idle_period_clears_window(
    limiter,
    clock,
):

    for _ in range(3):

        limiter.check_and_record()

    clock.advance(3600)

    assert limiter.request_count == 0

    assert limiter.check_and_record().allowed is True


# ==========================================
# SECTION 10: Rejection does not extend window
# ==========================================

def test_rejection_does_not_extend_window(
    limiter,
    clock,
):

    for _ in range(3):

        limiter.check_and_record()

    clock.advance(30)

    rejected = limiter.check_and_record()

    assert rejected.allowed is False

    assert rejected.retry_after_seconds == 30

    clock.advance(30)

    admitted = limiter.check_and_record()

    assert admitted.allowed is True

    assert limiter.request_count == 1


# ==========================================
# SECTION 11: Independent limiter instances
# ==========================================

def test_limiter_instances_are_independent(clock):

    first = SlidingWindowRateLimiter(
        max_requests=1,
        window_seconds=60,
        clock=clock,
    )

    second = SlidingWindowRateLimiter(
        max_requests=1,
        window_seconds=60,
        clock=clock,
    )

    assert first.check_and_record().allowed is True

    assert first.check_and_record().allowed is False

    assert second.request_count == 0

    assert second.check_and_record().allowed is True


# ==========================================
# SECTION 12: Thread-safe request admission
# ==========================================

def test_simultaneous_requests_respect_quota(clock):

    worker_count = 20

    request_limit = 5

    limiter = SlidingWindowRateLimiter(
        max_requests=request_limit,
        window_seconds=60,
        clock=clock,
    )

    barrier = Barrier(worker_count)

    def submit_request():

        barrier.wait(timeout=10)

        return limiter.check_and_record()

    with ThreadPoolExecutor(
        max_workers=worker_count,
    ) as executor:

        futures = [
            executor.submit(submit_request)
            for _ in range(worker_count)
        ]

        decisions = [
            future.result(timeout=15)
            for future in futures
        ]

    allowed = [
        decision
        for decision in decisions
        if decision.allowed
    ]

    rejected = [
        decision
        for decision in decisions
        if not decision.allowed
    ]

    assert len(allowed) == request_limit

    assert len(rejected) == (
        worker_count - request_limit
    )

    assert limiter.request_count == request_limit

    assert all(
        decision.retry_after_seconds == 0
        for decision in allowed
    )

    assert all(
        decision.retry_after_seconds == 60
        for decision in rejected
    )


# ==========================================
# SECTION 13: Shared application configuration
# ==========================================

def test_shared_rate_limiter_configuration():

    assert isinstance(
        api_rate_limiter,
        SlidingWindowRateLimiter,
    )

    assert (
        api_rate_limiter.max_requests
        == config.API_RATE_LIMIT_REQUESTS
    )

    assert (
        api_rate_limiter.window_seconds
        == config.API_RATE_LIMIT_WINDOW_SECONDS
    )