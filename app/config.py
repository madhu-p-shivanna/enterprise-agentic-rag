
from pathlib import Path
import os

from dotenv import load_dotenv


# ==========================================
# 1. Project paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load environment variables from the root .env file
load_dotenv(PROJECT_ROOT / ".env")


# ==========================================
# 2. Application settings
# ==========================================

APP_NAME = "Enterprise Agentic RAG"
APP_VERSION = "0.1.0"

# Dedicated application REST API authentication key.
# This credential is independent of LLM provider keys.
APP_API_KEY = os.getenv("APP_API_KEY", "")


# ==========================================
# 3. API rate limiting and resource protection
# ==========================================

def read_integer_setting(
    name: str,
    default: int,
) -> int:
    """Read an integer environment setting safely."""

    raw_value = os.getenv(name, str(default))

    try:
        return int(raw_value)

    except (TypeError, ValueError):
        raise ValueError(
            f"Invalid integer configuration for {name}."
        ) from None


# Maximum admitted requests within the sliding window.
API_RATE_LIMIT_REQUESTS = read_integer_setting(
    "API_RATE_LIMIT_REQUESTS",
    10,
)

# Sliding window duration in seconds.
API_RATE_LIMIT_WINDOW_SECONDS = read_integer_setting(
    "API_RATE_LIMIT_WINDOW_SECONDS",
    60,
)

# Maximum simultaneous LangGraph executions.
API_MAX_CONCURRENT_REQUESTS = read_integer_setting(
    "API_MAX_CONCURRENT_REQUESTS",
    3,
)


# ==========================================
# 4. Data and storage paths
# ==========================================

DATA_DIR = PROJECT_ROOT / "data"

SAMPLE_DOCUMENTS_DIR = DATA_DIR / "sample_documents"

CHROMA_DB_DIR = PROJECT_ROOT / "storage" / "chroma_db"


# ==========================================
# 5. OpenAI configuration
# ==========================================

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

OPENAI_MODEL = os.getenv(
    "OPENAI_MODEL",
    "gpt-4o-mini",
)

OPENAI_EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    "text-embedding-3-small",
)


# ==========================================
# 6. Google Gemini configuration
# ==========================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash",
)


# ==========================================
# 7. Groq configuration
# ==========================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile",
)

GROQ_TIMEOUT = float(
    os.getenv("GROQ_TIMEOUT", "30")
)

GROQ_MAX_RETRIES = int(
    os.getenv("GROQ_MAX_RETRIES", "2")
)


# ==========================================
# 8. Provider configuration validation
# ==========================================

def validate_openai_config() -> None:
    """Validate that an OpenAI API key is configured."""

    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is missing. "
            "Add it to the project-root .env file."
        )


def validate_gemini_config() -> None:
    """Validate that a Gemini API key is configured."""

    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing. "
            "Add it to the project-root .env file."
        )


def validate_groq_config() -> None:
    """Validate that a Groq API key is configured."""

    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing. "
            "Add it to the project-root .env file."
        )


# ==========================================
# 9. Application authentication validation
# ==========================================

def validate_app_api_key_config() -> None:
    """Validate the application authentication configuration."""

    if not isinstance(APP_API_KEY, str):
        raise ValueError(
            "Application API authentication is not configured."
        )

    if not APP_API_KEY.strip():
        raise ValueError(
            "Application API authentication is not configured."
        )

    if APP_API_KEY != APP_API_KEY.strip():
        raise ValueError(
            "Application API authentication configuration is invalid."
        )

    if len(APP_API_KEY) < 32:
        raise ValueError(
            "Application API authentication configuration is invalid."
        )

    if not APP_API_KEY.isascii() or not all(
        character.isalnum() or character in "-_"
        for character in APP_API_KEY
    ):
        raise ValueError(
            "Application API authentication configuration is invalid."
        )


# ==========================================
# 10. Rate limiting configuration validation
# ==========================================

def validate_rate_limit_config() -> None:
    """Validate API rate limiting and concurrency settings."""

    settings = (
        (
            "API_RATE_LIMIT_REQUESTS",
            API_RATE_LIMIT_REQUESTS,
            1,
            10000,
        ),
        (
            "API_RATE_LIMIT_WINDOW_SECONDS",
            API_RATE_LIMIT_WINDOW_SECONDS,
            1,
            3600,
        ),
        (
            "API_MAX_CONCURRENT_REQUESTS",
            API_MAX_CONCURRENT_REQUESTS,
            1,
            100,
        ),
    )

    for name, value, minimum, maximum in settings:

        # Reject non-integer values, including booleans.
        if type(value) is not int:
            raise ValueError(
                f"{name} must be an integer."
            )

        # Reject values outside the permitted range.
        if not minimum <= value <= maximum:
            raise ValueError(
                f"{name} must be between "
                f"{minimum} and {maximum}."
            )
