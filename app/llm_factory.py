"""Centralized multi-provider LLM factory."""

from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    GROQ_TIMEOUT,
    GROQ_MAX_RETRIES,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    validate_groq_config,
    validate_openai_config,
    validate_gemini_config,
)


LLMProvider = Literal["groq", "openai", "gemini"]


def get_llm(provider: LLMProvider = "groq") -> BaseChatModel:
    """Create an LLM client for the selected provider."""

    provider = provider.strip().lower()

    if provider == "groq":
        from langchain_groq import ChatGroq

        validate_groq_config()

        return ChatGroq(
            model=GROQ_MODEL,
            api_key=GROQ_API_KEY,
            temperature=0,
            timeout=GROQ_TIMEOUT,
            max_retries=GROQ_MAX_RETRIES,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        validate_openai_config()

        return ChatOpenAI(
            model=OPENAI_MODEL,
            api_key=OPENAI_API_KEY,
            temperature=0,
            timeout=30,
            max_retries=2,
        )

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        validate_gemini_config()

        return ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GEMINI_API_KEY,
            temperature=0,
            timeout=30,
            max_retries=2,
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")


def get_groq_llm() -> BaseChatModel:
    """Provide backward-compatible access to Groq."""

    return get_llm("groq")
