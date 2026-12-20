"""Pydantic schemas for the Enterprise Agentic RAG API."""

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from guardrails.input_guardrails import (
    MAX_QUESTION_LENGTH,
    InputGuardrailError,
    validate_question,
    contains_unsafe_control_characters,
)


class QuestionRequest(BaseModel):
    """Validate incoming question requests."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        strict=True,
        hide_input_in_errors=True,
    )

    question: str = Field(
        ...,
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
        description="Question submitted to the AI assistant.",
    )

    @field_validator("question", mode="before")
    @classmethod
    def validate_raw_question(cls, value):
        """Inspect raw input before whitespace normalization."""

        if isinstance(value, str):
            if contains_unsafe_control_characters(value):
                raise InputGuardrailError(
                    "Question contains unsupported control characters."
                )

            return value.strip()

        return value

    @field_validator("question", mode="after")
    @classmethod
    def validate_normalized_question(cls, value: str) -> str:
        """Apply shared input validation to the normalized question."""

        return validate_question(value)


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