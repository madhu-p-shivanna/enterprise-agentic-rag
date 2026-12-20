"""Essential unit tests for the multi-provider LLM factory."""

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from app import llm_factory as factory


pytestmark = pytest.mark.unit


PROVIDERS = [
    ("groq", "langchain_groq", "ChatGroq"),
    ("openai", "langchain_openai", "ChatOpenAI"),
    (
        "gemini",
        "langchain_google_genai",
        "ChatGoogleGenerativeAI",
    ),
]


def mock_provider(monkeypatch, module_name, class_name):
    module = ModuleType(module_name)
    client = Mock()
    constructor = Mock(return_value=client)

    setattr(module, class_name, constructor)
    monkeypatch.setitem(sys.modules, module_name, module)

    return constructor, client


@pytest.mark.parametrize(
    "provider,module_name,class_name",
    PROVIDERS,
)
def test_provider_initialization(
    monkeypatch, provider, module_name, class_name
):
    constructor, client = mock_provider(
        monkeypatch, module_name, class_name
    )

    validator = Mock()
    monkeypatch.setattr(
        factory, f"validate_{provider}_config", validator
    )

    model = "test-model"
    api_key = "synthetic-test-key"

    monkeypatch.setattr(
        factory, f"{provider.upper()}_MODEL", model
    )
    monkeypatch.setattr(
        factory, f"{provider.upper()}_API_KEY", api_key
    )

    if provider == "groq":
        monkeypatch.setattr(factory, "GROQ_TIMEOUT", 45)
        monkeypatch.setattr(factory, "GROQ_MAX_RETRIES", 3)
        timeout, retries = 45, 3
    else:
        timeout, retries = 30, 2

    result = factory.get_llm(
        f"  {provider.upper()}  "
    )

    expected = {
        "model": model,
        "temperature": 0,
        "timeout": timeout,
        "max_retries": retries,
    }

    key_name = (
        "google_api_key"
        if provider == "gemini"
        else "api_key"
    )

    expected[key_name] = api_key

    validator.assert_called_once_with()
    constructor.assert_called_once_with(**expected)

    assert result is client


def test_default_provider_is_groq(monkeypatch):
    constructor, client = mock_provider(
        monkeypatch, "langchain_groq", "ChatGroq"
    )

    validator = Mock()
    monkeypatch.setattr(
        factory, "validate_groq_config", validator
    )

    assert factory.get_llm() is client

    validator.assert_called_once_with()
    constructor.assert_called_once()


def test_unsupported_provider_rejected():
    with pytest.raises(
        ValueError,
        match="Unsupported LLM provider: unknown",
    ):
        factory.get_llm("  UNKNOWN  ")


@pytest.mark.parametrize(
    "provider,module_name,class_name",
    PROVIDERS,
)
def test_configuration_failure_prevents_initialization(
    monkeypatch, provider, module_name, class_name
):
    constructor, _ = mock_provider(
        monkeypatch, module_name, class_name
    )

    validator = Mock(
        side_effect=ValueError("Invalid test configuration")
    )

    monkeypatch.setattr(
        factory, f"validate_{provider}_config", validator
    )

    with pytest.raises(
        ValueError,
        match="Invalid test configuration",
    ):
        factory.get_llm(provider)

    validator.assert_called_once_with()
    constructor.assert_not_called()


def test_get_groq_llm_backward_compatibility(monkeypatch):
    client = Mock()
    get_llm = Mock(return_value=client)

    monkeypatch.setattr(factory, "get_llm", get_llm)

    assert factory.get_groq_llm() is client

    get_llm.assert_called_once_with("groq")