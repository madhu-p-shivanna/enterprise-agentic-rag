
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


# ==========================================
# 3. Data and storage paths
# ==========================================

DATA_DIR = PROJECT_ROOT / "data"

SAMPLE_DOCUMENTS_DIR = DATA_DIR / "sample_documents"

CHROMA_DB_DIR = PROJECT_ROOT / "storage" / "chroma_db"


# ==========================================
# 4. OpenAI configuration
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
# 5. Google Gemini configuration
# ==========================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash",
)


# ==========================================
# 6. Groq configuration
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
# 7. Configuration validation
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