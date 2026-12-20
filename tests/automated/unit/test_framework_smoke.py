"""
Smoke tests for the permanent automated testing framework.

These tests verify pytest functionality without accessing
external services, LLM providers or persistent databases.
"""

import asyncio
from unittest.mock import Mock, AsyncMock

import pytest


pytestmark = pytest.mark.unit


# ==========================================
# TEST 1: Basic assertion
# ==========================================

def test_basic_assertion():

    assert 2 + 3 == 5


# ==========================================
# TEST 2: Parameterized testing
# ==========================================

@pytest.mark.parametrize(
    "first, second, expected",
    [
        (2, 3, 5),
        (0, 0, 0),
        (-2, 2, 0),
        (10, 20, 30),
    ],
)
def test_parameterized_addition(
    first,
    second,
    expected,
):

    assert first + second == expected


# ==========================================
# TEST 3: Fixture support
# ==========================================

@pytest.fixture
def sample_document():

    return {
        "file_name": "sample.txt",
        "content": "Enterprise employee policy",
    }


def test_fixture_support(sample_document):

    assert sample_document["file_name"] == "sample.txt"

    assert (
        sample_document["content"]
        == "Enterprise employee policy"
    )


# ==========================================
# TEST 4: Exception verification
# ==========================================

def test_expected_exception():

    with pytest.raises(ZeroDivisionError):

        _ = 10 / 0


# ==========================================
# TEST 5: Asynchronous testing
# ==========================================

@pytest.mark.asyncio
async def test_async_execution():

    async def calculate():

        await asyncio.sleep(0)

        return 25 * 4

    result = await calculate()

    assert result == 100


# ==========================================
# TEST 6: Synchronous mocking
# ==========================================

def test_mock_support():

    mock_llm = Mock()

    mock_llm.invoke.return_value = (
        "Mocked LLM response"
    )

    result = mock_llm.invoke(
        "What is machine learning?"
    )

    assert result == "Mocked LLM response"

    mock_llm.invoke.assert_called_once_with(
        "What is machine learning?"
    )


# ==========================================
# TEST 7: Asynchronous mocking
# ==========================================

@pytest.mark.asyncio
async def test_async_mock_support():

    mock_llm = AsyncMock()

    mock_llm.ainvoke.return_value = (
        "Mocked asynchronous LLM response"
    )

    result = await mock_llm.ainvoke(
        "Explain retrieval augmented generation."
    )

    assert (
        result
        == "Mocked asynchronous LLM response"
    )

    mock_llm.ainvoke.assert_awaited_once_with(
        "Explain retrieval augmented generation."
    )


# ==========================================
# TEST 8: Live test exclusion marker
# ==========================================

@pytest.mark.live
def test_live_marker_example():

    # This is a harmless placeholder used to verify
    # that live tests are excluded by default.

    assert True