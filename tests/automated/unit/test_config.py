"""
Permanent unit tests for application configuration.

Tests cover environment variable parsing, provider
configuration, application authentication and resource
protection settings.

All configuration changes are temporary and isolated
using pytest monkeypatch.

No real credentials or external API calls are required.
"""

from pathlib import Path
from unittest.mock import Mock

import pytest

from app import config


pytestmark = pytest.mark.unit


# ==========================================
# SECTION 1: Integer environment settings
# ==========================================

TEST_ENV_NAME = "TEST_ENTERPRISE_RAG_INTEGER"


def test_integer_setting_default(monkeypatch):

    monkeypatch.delenv(
        TEST_ENV_NAME,
        raising=False,
    )

    result = config.read_integer_setting(
        TEST_ENV_NAME,
        10,
    )

    assert result == 10

    assert type(result) is int


@pytest.mark.parametrize(
    "raw_value,expected",
    [
        ("10", 10),
        ("0", 0),
        ("-5", -5),
        (" 60 ", 60),
        ("+3", 3),
    ],
)
def test_valid_integer_environment_setting(
    monkeypatch,
    raw_value,
    expected,
):

    monkeypatch.setenv(
        TEST_ENV_NAME,
        raw_value,
    )

    result = config.read_integer_setting(
        TEST_ENV_NAME,
        10,
    )

    assert result == expected

    assert type(result) is int


@pytest.mark.parametrize(
    "raw_value",
    [
        "",
        " ",
        "abc",
        "1.5",
        "True",
        "10 seconds",
    ],
)
def test_invalid_integer_environment_setting(
    monkeypatch,
    raw_value,
):

    monkeypatch.setenv(
        TEST_ENV_NAME,
        raw_value,
    )

    with pytest.raises(ValueError) as error:

        config.read_integer_setting(
            TEST_ENV_NAME,
            10,
        )

    assert str(error.value) == (
        f"Invalid integer configuration "
        f"for {TEST_ENV_NAME}."
    )


def test_integer_setting_type_error(monkeypatch):

    monkeypatch.setattr(
        config.os,
        "getenv",
        Mock(return_value=None),
    )

    with pytest.raises(ValueError) as error:

        config.read_integer_setting(
            TEST_ENV_NAME,
            10,
        )

    assert str(error.value) == (
        f"Invalid integer configuration "
        f"for {TEST_ENV_NAME}."
    )


def test_invalid_integer_value_not_exposed(
    monkeypatch,
):

    synthetic_value = (
        "SyntheticConfidentialValue"
    )

    monkeypatch.setenv(
        TEST_ENV_NAME,
        synthetic_value,
    )

    with pytest.raises(ValueError) as error:

        config.read_integer_setting(
            TEST_ENV_NAME,
            10,
        )

    assert synthetic_value not in str(error.value)

    assert error.value.__suppress_context__ is True


# ==========================================
# SECTION 2: Provider configuration
# ==========================================

PROVIDER_SETTINGS = [
    (
        "OPENAI_API_KEY",
        config.validate_openai_config,
    ),
    (
        "GEMINI_API_KEY",
        config.validate_gemini_config,
    ),
    (
        "GROQ_API_KEY",
        config.validate_groq_config,
    ),
]


@pytest.mark.parametrize(
    "setting_name,validator",
    PROVIDER_SETTINGS,
)
def test_configured_provider_key(
    monkeypatch,
    setting_name,
    validator,
):

    monkeypatch.setattr(
        config,
        setting_name,
        "SyntheticProviderCredential",
    )

    assert validator() is None


@pytest.mark.parametrize(
    "setting_name,validator",
    PROVIDER_SETTINGS,
)
@pytest.mark.parametrize(
    "missing_value",
    ["", None],
)
def test_missing_provider_key(
    monkeypatch,
    setting_name,
    validator,
    missing_value,
):

    monkeypatch.setattr(
        config,
        setting_name,
        missing_value,
    )

    with pytest.raises(ValueError) as error:

        validator()

    assert str(error.value) == (
        f"{setting_name} is missing. "
        "Add it to the project-root .env file."
    )


# ==========================================
# SECTION 3: Valid application API keys
# ==========================================

@pytest.mark.parametrize(
    "api_key",
    [
        "A" * 32,
        "A" * 43,
        "A" * 64,
        "AbCdEf0123456789" * 2,
        "A" * 30 + "-_",
    ],
)
def test_valid_application_api_key(
    monkeypatch,
    api_key,
):

    monkeypatch.setattr(
        config,
        "APP_API_KEY",
        api_key,
    )

    assert (
        config.validate_app_api_key_config()
        is None
    )


# ==========================================
# SECTION 4: Missing application API keys
# ==========================================

@pytest.mark.parametrize(
    "api_key",
    [
        "",
        " ",
        "\t\n",
        None,
        123,
        True,
        [],
        {},
    ],
)
def test_missing_application_api_key(
    monkeypatch,
    api_key,
):

    monkeypatch.setattr(
        config,
        "APP_API_KEY",
        api_key,
    )

    with pytest.raises(ValueError) as error:

        config.validate_app_api_key_config()

    assert str(error.value) == (
        "Application API authentication "
        "is not configured."
    )


# ==========================================
# SECTION 5: Invalid application API keys
# ==========================================

@pytest.mark.parametrize(
    "api_key",
    [
        "A",
        "A" * 31,
        " " + "A" * 32,
        "A" * 32 + " ",
        "\t" + "A" * 32,
        "A" * 16 + " " + "B" * 16,
        "A" * 32 + "!",
        "A" * 32 + ".",
        "A" * 32 + "/",
        "A" * 32 + "=",
        "A" * 32 + "\u00e9",
        "A" * 32 + "\u0c95",
    ],
)
def test_invalid_application_api_key(
    monkeypatch,
    api_key,
):

    monkeypatch.setattr(
        config,
        "APP_API_KEY",
        api_key,
    )

    with pytest.raises(ValueError) as error:

        config.validate_app_api_key_config()

    assert str(error.value) == (
        "Application API authentication "
        "configuration is invalid."
    )


def test_invalid_application_key_not_exposed(
    monkeypatch,
):

    synthetic_key = (
        "SyntheticConfidentialApplicationKey!"
    )

    monkeypatch.setattr(
        config,
        "APP_API_KEY",
        synthetic_key,
    )

    with pytest.raises(ValueError) as error:

        config.validate_app_api_key_config()

    assert synthetic_key not in str(error.value)


# ==========================================
# SECTION 6: Isolated resource configuration
# ==========================================

@pytest.fixture
def valid_resource_config(monkeypatch):

    monkeypatch.setattr(
        config,
        "API_RATE_LIMIT_REQUESTS",
        10,
    )

    monkeypatch.setattr(
        config,
        "API_RATE_LIMIT_WINDOW_SECONDS",
        60,
    )

    monkeypatch.setattr(
        config,
        "API_MAX_CONCURRENT_REQUESTS",
        3,
    )


# ==========================================
# SECTION 7: Valid resource configuration
# ==========================================

@pytest.mark.parametrize(
    "requests,window,concurrency",
    [
        (1, 1, 1),
        (10, 60, 3),
        (100, 300, 10),
        (10000, 3600, 100),
    ],
)
def test_valid_resource_configuration(
    monkeypatch,
    requests,
    window,
    concurrency,
):

    monkeypatch.setattr(
        config,
        "API_RATE_LIMIT_REQUESTS",
        requests,
    )

    monkeypatch.setattr(
        config,
        "API_RATE_LIMIT_WINDOW_SECONDS",
        window,
    )

    monkeypatch.setattr(
        config,
        "API_MAX_CONCURRENT_REQUESTS",
        concurrency,
    )

    assert config.validate_rate_limit_config() is None


# ==========================================
# SECTION 8: Invalid resource setting types
# ==========================================

@pytest.mark.parametrize(
    "setting_name",
    [
        "API_RATE_LIMIT_REQUESTS",
        "API_RATE_LIMIT_WINDOW_SECONDS",
        "API_MAX_CONCURRENT_REQUESTS",
    ],
)
@pytest.mark.parametrize(
    "invalid_value",
    [
        None,
        True,
        False,
        1.5,
        "10",
    ],
)
def test_invalid_resource_setting_type(
    monkeypatch,
    valid_resource_config,
    setting_name,
    invalid_value,
):

    monkeypatch.setattr(
        config,
        setting_name,
        invalid_value,
    )

    with pytest.raises(ValueError) as error:

        config.validate_rate_limit_config()

    assert str(error.value) == (
        f"{setting_name} must be an integer."
    )


# ==========================================
# SECTION 9: Invalid resource setting ranges
# ==========================================

@pytest.mark.parametrize(
    "setting_name,invalid_value,maximum",
    [
        ("API_RATE_LIMIT_REQUESTS", 0, 10000),
        ("API_RATE_LIMIT_REQUESTS", -1, 10000),
        ("API_RATE_LIMIT_REQUESTS", 10001, 10000),

        ("API_RATE_LIMIT_WINDOW_SECONDS", 0, 3600),
        ("API_RATE_LIMIT_WINDOW_SECONDS", -1, 3600),
        ("API_RATE_LIMIT_WINDOW_SECONDS", 3601, 3600),

        ("API_MAX_CONCURRENT_REQUESTS", 0, 100),
        ("API_MAX_CONCURRENT_REQUESTS", -1, 100),
        ("API_MAX_CONCURRENT_REQUESTS", 101, 100),
    ],
)
def test_invalid_resource_setting_range(
    monkeypatch,
    valid_resource_config,
    setting_name,
    invalid_value,
    maximum,
):

    monkeypatch.setattr(
        config,
        setting_name,
        invalid_value,
    )

    with pytest.raises(ValueError) as error:

        config.validate_rate_limit_config()

    assert str(error.value) == (
        f"{setting_name} must be between "
        f"1 and {maximum}."
    )


# ==========================================
# SECTION 10: Resource error sanitization
# ==========================================

def test_invalid_resource_value_not_exposed(
    monkeypatch,
    valid_resource_config,
):

    synthetic_value = (
        "SyntheticConfidentialConfiguration"
    )

    monkeypatch.setattr(
        config,
        "API_RATE_LIMIT_REQUESTS",
        synthetic_value,
    )

    with pytest.raises(ValueError) as error:

        config.validate_rate_limit_config()

    assert synthetic_value not in str(error.value)

    assert str(error.value) == (
        "API_RATE_LIMIT_REQUESTS must be an integer."
    )


# ==========================================
# SECTION 11: Application paths
# ==========================================

def test_project_root_path():

    assert config.PROJECT_ROOT.is_absolute()

    expected_root = (
        Path(config.__file__).resolve().parent.parent
    )

    assert config.PROJECT_ROOT == expected_root


def test_data_directory_path():

    assert config.DATA_DIR == (
        config.PROJECT_ROOT / "data"
    )


def test_sample_documents_directory_path():

    assert config.SAMPLE_DOCUMENTS_DIR == (
        config.DATA_DIR / "sample_documents"
    )


def test_chroma_database_directory_path():

    assert config.CHROMA_DB_DIR == (
        config.PROJECT_ROOT
        / "storage"
        / "chroma_db"
    )


# ==========================================
# SECTION 12: Application identity
# ==========================================

def test_application_identity():

    assert config.APP_NAME == (
        "Enterprise Agentic RAG"
    )

    assert config.APP_VERSION == "0.1.0"