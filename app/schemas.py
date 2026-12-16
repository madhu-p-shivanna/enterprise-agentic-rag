"""Pydantic schemas for the Enterprise Agentic RAG API."""

from pydantic import BaseModel, ConfigDict, Field


class QuestionRequest(BaseModel):
    """Validate incoming question requests."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Question submitted to the AI assistant.",
    )


class QuestionResponse(BaseModel):
    """Define the question-answering API response."""

    question: str
    intent: str
    answer: str
    sources: list[str]
    validation_status: str


class HealthResponse(BaseModel):
    """Define the health check response."""

    status: str
    service: str
    version: str
