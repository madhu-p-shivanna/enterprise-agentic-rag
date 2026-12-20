"""
Permanent unit tests for concurrency protection.

Tests cover configuration validation, execution slot
reservation, capacity exhaustion, automatic release,
exception recovery, instance isolation and thread safety.

No external API calls are required.
"""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from app import config

from app.rate_limiter import (
    ConcurrencyLimiter,
    ConcurrencyLimitExceeded,
    api_concurrency_limiter,
)


pytestmark = pytest.mark.unit


# ==========================================
# SECTION 1: Test fixture
# ==========================================

@pytest.fixture
def limiter():

    return ConcurrencyLimiter(
        max_concurrent_requests=3,
    )


# ==========================================
# SECTION 2: Valid configuration
# ==========================================

@pytest.mark.parametrize(
    "capacity",
    [1, 3, 10, 100],
)
def test_valid_configuration(capacity):

    limiter = ConcurrencyLimiter(
        max_concurrent_requests=capacity,
    )

    assert limiter.max_concurrent_requests == capacity

    assert limiter.active_requests == 0


# ==========================================
# SECTION 3: Invalid configuration
# ==========================================

@pytest.mark.parametrize(
    "capacity",
    [
        0,
        -1,
        101,
        1.5,
        "3",
        True,
        False,
        None,
    ],
)
def test_invalid_configuration(capacity):

    with pytest.raises(
        ValueError,
        match=(
            "Maximum concurrent requests "
            "configuration is invalid."
        ),
    ):

        ConcurrencyLimiter(
            max_concurrent_requests=capacity,
        )


# ==========================================
# SECTION 4: Exception inheritance
# ==========================================

def test_concurrency_exception_inheritance():

    assert issubclass(
        ConcurrencyLimitExceeded,
        RuntimeError,
    )


# ==========================================
# SECTION 5: Slot reservation and release
# ==========================================

def test_initial_active_requests(limiter):

    assert limiter.active_requests == 0


def test_single_slot_reservation(limiter):

    with limiter.slot() as result:

        assert result is None

        assert limiter.active_requests == 1

    assert limiter.active_requests == 0


def test_multiple_slot_reservations(limiter):

    with limiter.slot():

        assert limiter.active_requests == 1

        with limiter.slot():

            assert limiter.active_requests == 2

            with limiter.slot():

                assert limiter.active_requests == 3

            assert limiter.active_requests == 2

        assert limiter.active_requests == 1

    assert limiter.active_requests == 0


# ==========================================
# SECTION 6: Capacity exhaustion
# ==========================================

def test_capacity_exhaustion(limiter):

    with limiter.slot():

        with limiter.slot():

            with limiter.slot():

                assert limiter.active_requests == 3

                with pytest.raises(
                    ConcurrencyLimitExceeded,
                    match=(
                        "Concurrent execution "
                        "capacity is exhausted."
                    ),
                ):

                    with limiter.slot():

                        pytest.fail(
                            "An exhausted limiter "
                            "must not admit a request."
                        )

                assert limiter.active_requests == 3

    assert limiter.active_requests == 0


def test_repeated_rejections_preserve_count():

    limiter = ConcurrencyLimiter(
        max_concurrent_requests=1,
    )

    with limiter.slot():

        for _ in range(10):

            with pytest.raises(
                ConcurrencyLimitExceeded,
            ):

                with limiter.slot():

                    pytest.fail(
                        "Unexpected admission."
                    )

            assert limiter.active_requests == 1

    assert limiter.active_requests == 0


# ==========================================
# SECTION 7: Capacity recovery
# ==========================================

def test_capacity_recovers_after_release():

    limiter = ConcurrencyLimiter(
        max_concurrent_requests=1,
    )

    with limiter.slot():

        assert limiter.active_requests == 1

        with pytest.raises(
            ConcurrencyLimitExceeded,
        ):

            with limiter.slot():

                pytest.fail(
                    "Unexpected admission."
                )

    assert limiter.active_requests == 0

    with limiter.slot():

        assert limiter.active_requests == 1

    assert limiter.active_requests == 0


def test_repeated_slot_reuse(limiter):

    for _ in range(20):

        with limiter.slot():

            assert limiter.active_requests == 1

        assert limiter.active_requests == 0


# ==========================================
# SECTION 8: Exception recovery
# ==========================================

@pytest.mark.parametrize(
    "exception_type",
    [
        RuntimeError,
        ValueError,
        TimeoutError,
        KeyboardInterrupt,
    ],
)
def test_slot_released_after_exception(
    limiter,
    exception_type,
):

    with pytest.raises(
        exception_type,
        match="Synthetic execution failure",
    ):

        with limiter.slot():

            assert limiter.active_requests == 1

            raise exception_type(
                "Synthetic execution failure"
            )

    assert limiter.active_requests == 0

    with limiter.slot():

        assert limiter.active_requests == 1

    assert limiter.active_requests == 0


def test_nested_exception_releases_correct_slot(
    limiter,
):

    with limiter.slot():

        assert limiter.active_requests == 1

        with pytest.raises(RuntimeError):

            with limiter.slot():

                assert limiter.active_requests == 2

                raise RuntimeError(
                    "Synthetic nested failure"
                )

        assert limiter.active_requests == 1

    assert limiter.active_requests == 0


# ==========================================
# SECTION 9: Independent limiter instances
# ==========================================

def test_independent_limiter_instances():

    first = ConcurrencyLimiter(
        max_concurrent_requests=1,
    )

    second = ConcurrencyLimiter(
        max_concurrent_requests=1,
    )

    with first.slot():

        assert first.active_requests == 1

        assert second.active_requests == 0

        with second.slot():

            assert first.active_requests == 1

            assert second.active_requests == 1

        assert second.active_requests == 0

    assert first.active_requests == 0


# ==========================================
# SECTION 10: Simultaneous execution protection
# ==========================================

def test_simultaneous_requests_respect_capacity():

    worker_count = 12

    capacity = 3

    limiter = ConcurrencyLimiter(
        max_concurrent_requests=capacity,
    )

    start_barrier = Barrier(worker_count)

    decision_barrier = Barrier(worker_count)

    def execute_request():

        start_barrier.wait(timeout=10)

        try:

            with limiter.slot():

                # Keep admitted slots reserved until
                # every worker has attempted admission.
                decision_barrier.wait(timeout=10)

                return True

        except ConcurrencyLimitExceeded:

            decision_barrier.wait(timeout=10)

            return False

    with ThreadPoolExecutor(
        max_workers=worker_count,
    ) as executor:

        futures = [
            executor.submit(execute_request)
            for _ in range(worker_count)
        ]

        results = [
            future.result(timeout=25)
            for future in futures
        ]

    assert results.count(True) == capacity

    assert results.count(False) == (
        worker_count - capacity
    )

    assert limiter.active_requests == 0

    # Verify capacity remains reusable.
    with limiter.slot():

        assert limiter.active_requests == 1

    assert limiter.active_requests == 0


# ==========================================
# SECTION 11: Shared application configuration
# ==========================================

def test_shared_concurrency_limiter_configuration():

    assert isinstance(
        api_concurrency_limiter,
        ConcurrencyLimiter,
    )

    assert (
        api_concurrency_limiter.max_concurrent_requests
        == config.API_MAX_CONCURRENT_REQUESTS
    )