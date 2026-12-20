
"""FastAPI application for Enterprise Agentic RAG."""

import asyncio
import logging

from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Request,
)

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.auth import require_api_key

from app.config import APP_NAME, APP_VERSION

from app.rate_limiter import (
    ConcurrencyLimitExceeded,
    api_rate_limiter,
    api_concurrency_limiter,
)

from app.schemas import (
    HealthResponse,
    QuestionRequest,
    QuestionResponse,
)

from guardrails.prompt_guardrails import (
    PromptInjectionError,
    validate_prompt_injection,
)

from guardrails.output_guardrails import (
    OutputGuardrailError,
    SENSITIVE_OUTPUT_MESSAGE,
    OUTPUT_SECURITY_ERROR_MESSAGE,
    validate_output,
    validate_response_output,
)

from graph.rag_graph import rag_graph


logger = logging.getLogger(__name__)


# ==========================================
# 1. API configuration
# ==========================================

REQUEST_TIMEOUT_SECONDS = 90.0

CONCURRENCY_RETRY_AFTER_SECONDS = 1

RATE_LIMIT_ERROR_MESSAGE = (
    "API rate limit exceeded. Please try again later."
)

CONCURRENCY_LIMIT_ERROR_MESSAGE = (
    "Concurrent execution capacity is exhausted. "
    "Please try again later."
)

RESOURCE_PROTECTION_ERROR_MESSAGE = (
    "API resource protection is temporarily unavailable."
)


# ==========================================
# 2. Safe validation messages
# ==========================================

SAFE_VALIDATION_MESSAGES = {
    "missing": "Required field is missing.",
    "string_type": "Question must be a string.",
    "string_too_short": "Question cannot be empty.",
    "string_too_long": (
        "Question exceeds the maximum allowed length."
    ),
    "extra_forbidden": "Unexpected fields are not allowed.",
    "value_error": (
        "Question failed input security validation."
    ),
    "json_invalid": "Request body contains invalid JSON.",
    "model_attributes_type": (
        "Request body must be a JSON object."
    ),
    "model_type": "Request body must be a JSON object.",
}


SAFE_SECURITY_MESSAGES = {
    "blocked_invalid_input": (
        "Question failed input security validation."
    ),
    "blocked_prompt_injection": (
        "Question contains potentially unsafe instructions."
    ),
    "blocked_sensitive_input": (
        "Question may contain sensitive information."
    ),
}


INTERNAL_ERROR_MESSAGE = (
    "An internal error occurred while processing your question. "
    "Please try again."
)


SECURITY_FAILURE_STATUSES = {
    "failed_input_security",
    "failed_output_security",
}


ALLOWED_RESPONSE_INTENTS = {
    "document_search",
    "general_question",
    "calculator",
}


ALLOWED_RESPONSE_STATUSES = {
    "passed_basic_checks",
    "passed_general_knowledge",
    "passed_calculator",
    "calculator_error",
    "warning_no_sources",
    "failed_empty_answer",
}


# ==========================================
# 3. FastAPI application
# ==========================================

app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description=(
        "REST API for the Enterprise Agentic RAG "
        "and AI Knowledge Automation Platform."
    ),
)


# ==========================================
# 4. Safe error response builders
# ==========================================

def build_security_error(
    error_type: str,
) -> HTTPException:

    if error_type not in SAFE_SECURITY_MESSAGES:

        error_type = "blocked_invalid_input"

    return HTTPException(
        status_code=422,
        detail=[
            {
                "type": error_type,
                "loc": ["body", "question"],
                "msg": SAFE_SECURITY_MESSAGES[error_type],
            }
        ],
    )


def build_security_failure() -> HTTPException:

    return HTTPException(
        status_code=500,
        detail=OUTPUT_SECURITY_ERROR_MESSAGE,
    )


def build_blocked_output_response() -> QuestionResponse:

    return QuestionResponse(
        question="",
        intent="blocked",
        answer=SENSITIVE_OUTPUT_MESSAGE,
        sources=[],
        validation_status="blocked_sensitive_output",
    )


def build_rate_limit_error(
    retry_after_seconds: int,
) -> HTTPException:

    return HTTPException(
        status_code=429,
        detail=RATE_LIMIT_ERROR_MESSAGE,
        headers={
            "Retry-After": str(retry_after_seconds),
        },
    )


def build_concurrency_limit_error() -> HTTPException:

    return HTTPException(
        status_code=503,
        detail=CONCURRENCY_LIMIT_ERROR_MESSAGE,
        headers={
            "Retry-After": str(
                CONCURRENCY_RETRY_AFTER_SECONDS
            ),
        },
    )


def build_resource_protection_error() -> HTTPException:

    return HTTPException(
        status_code=503,
        detail=RESOURCE_PROTECTION_ERROR_MESSAGE,
    )


# ==========================================
# 5. Authenticated rate limiting dependency
# ==========================================

async def enforce_api_rate_limit(
    authenticated: None = Depends(require_api_key),
) -> None:
    """Apply the shared rate limit after authentication."""

    try:

        decision = api_rate_limiter.check_and_record()

        if type(decision.allowed) is not bool:

            raise ValueError(
                "Invalid rate limit admission decision."
            )

        retry_after = decision.retry_after_seconds

        if type(retry_after) is not int:

            raise ValueError(
                "Invalid rate limit retry duration."
            )

        if decision.allowed:

            if retry_after != 0:

                raise ValueError(
                    "Invalid admitted request retry duration."
                )

        elif not (
            1 <= retry_after <= api_rate_limiter.window_seconds
        ):

            raise ValueError(
                "Invalid rejected request retry duration."
            )

    except Exception:

        logger.error(
            "API rate limiting operation failed."
        )

        raise build_resource_protection_error() from None

    if not decision.allowed:

        logger.warning(
            "Authenticated request rejected by API rate limiter."
        )

        raise build_rate_limit_error(
            retry_after
        ) from None

    return None


# ==========================================
# 6. Safe request validation error handler
# ==========================================

@app.exception_handler(RequestValidationError)
async def handle_request_validation_error(
    request: Request,
    error: RequestValidationError,
) -> JSONResponse:

    safe_errors = []

    for item in error.errors():

        error_type = item.get(
            "type",
            "validation_error",
        )

        if error_type not in SAFE_VALIDATION_MESSAGES:

            error_type = "validation_error"

        original_location = item.get("loc", ())

        if tuple(original_location) == (
            "body",
            "question",
        ):

            safe_location = ["body", "question"]

        else:

            safe_location = ["body"]

        safe_message = SAFE_VALIDATION_MESSAGES.get(
            error_type,
            "Request validation failed.",
        )

        safe_errors.append(
            {
                "type": error_type,
                "loc": safe_location,
                "msg": safe_message,
            }
        )

    logger.warning(
        "Request rejected by API validation."
    )

    return JSONResponse(
        status_code=422,
        content={
            "detail": safe_errors,
        },
    )


# ==========================================
# 7. Public health endpoint
# ==========================================

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
)
async def health_check() -> HealthResponse:

    return HealthResponse(
        status="healthy",
        service=APP_NAME,
        version=APP_VERSION,
    )


# ==========================================
# 8. Protected question answering endpoint
# ==========================================

@app.post(
    "/ask",
    response_model=QuestionResponse,
    tags=["Question Answering"],
    dependencies=[
        Depends(enforce_api_rate_limit),
    ],
)
async def ask_question(
    request: QuestionRequest,
) -> QuestionResponse:

    # --------------------------------------
    # 8A. Sensitive input protection
    # --------------------------------------

    try:

        validate_output(request.question)

    except OutputGuardrailError:

        logger.warning(
            "Request rejected by API sensitive input screening."
        )

        raise build_security_error(
            "blocked_sensitive_input"
        ) from None

    except Exception as error:

        logger.error(
            "API sensitive input screening failed. "
            "Error type: %s",
            type(error).__name__,
        )

        raise build_security_failure() from None


    # --------------------------------------
    # 8B. Prompt injection protection
    # --------------------------------------

    try:

        validate_prompt_injection(
            request.question
        )

    except PromptInjectionError:

        logger.warning(
            "Request rejected by API prompt security guardrail."
        )

        raise build_security_error(
            "blocked_prompt_injection"
        ) from None

    except Exception as error:

        logger.error(
            "API security validation failed. Error type: %s",
            type(error).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail=INTERNAL_ERROR_MESSAGE,
        ) from None


    # --------------------------------------
    # 8C. Protected asynchronous graph execution
    # --------------------------------------

    graph_error = None

    try:

        with api_concurrency_limiter.slot():

            try:

                result = await asyncio.wait_for(
                    rag_graph.ainvoke(
                        {
                            "question": request.question,
                        }
                    ),
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )

            except TimeoutError:

                graph_error = "timeout"

            except Exception as error:

                logger.error(
                    "Question processing failed. "
                    "Error type: %s",
                    type(error).__name__,
                )

                graph_error = "execution_failure"

    except ConcurrencyLimitExceeded:

        logger.warning(
            "Request rejected by API concurrency limiter."
        )

        raise build_concurrency_limit_error() from None

    except Exception:

        logger.error(
            "API concurrency protection operation failed."
        )

        raise build_resource_protection_error() from None


    # --------------------------------------
    # 8D. Safe graph execution errors
    # --------------------------------------

    if graph_error == "timeout":

        logger.warning(
            "Question processing timed out."
        )

        raise HTTPException(
            status_code=504,
            detail=(
                "Question processing timed out. "
                "Please try again."
            ),
        ) from None

    if graph_error == "execution_failure":

        raise HTTPException(
            status_code=500,
            detail=INTERNAL_ERROR_MESSAGE,
        ) from None


    # --------------------------------------
    # 8E. Graph security status inspection
    # --------------------------------------

    try:

        if not isinstance(result, dict):

            raise TypeError(
                "Invalid graph response."
            )

        validation_status = result.get(
            "validation_status"
        )

        if not isinstance(validation_status, str):

            raise TypeError(
                "Invalid validation status."
            )

        input_rejected = (
            result.get("input_allowed") is False
            or result.get("intent") == "blocked"
        )

    except Exception as error:

        logger.error(
            "Graph security status inspection failed. "
            "Error type: %s",
            type(error).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail=INTERNAL_ERROR_MESSAGE,
        ) from None


    # --------------------------------------
    # 8F. Graph security rejection handling
    # --------------------------------------

    if validation_status in SAFE_SECURITY_MESSAGES:

        logger.warning(
            "Request rejected by LangGraph security guardrail."
        )

        raise build_security_error(
            validation_status
        ) from None

    if validation_status in SECURITY_FAILURE_STATUSES:

        logger.warning(
            "LangGraph reported a security validation failure."
        )

        raise build_security_failure() from None

    if validation_status == "blocked_sensitive_output":

        logger.warning(
            "LangGraph response withheld by security policy."
        )

        return build_blocked_output_response()

    if input_rejected:

        logger.warning(
            "Request rejected by LangGraph input guardrail."
        )

        raise build_security_error(
            "blocked_invalid_input"
        ) from None


    # --------------------------------------
    # 8G. Final response security validation
    # --------------------------------------

    try:

        response_question = result.get(
            "question",
            request.question,
        )

        response_intent = result["intent"]

        response_answer = result["answer"]

        response_sources = result["sources"]

        validate_output(response_question)

        validate_output(response_intent)

        validate_output(validation_status)

        validated_answer, validated_sources = (
            validate_response_output(
                response_answer,
                response_sources,
            )
        )

        if response_intent not in ALLOWED_RESPONSE_INTENTS:

            raise ValueError(
                "Unexpected response intent."
            )

        if validation_status not in ALLOWED_RESPONSE_STATUSES:

            raise ValueError(
                "Unexpected validation status."
            )

        response = QuestionResponse(
            question=response_question,
            intent=response_intent,
            answer=validated_answer,
            sources=validated_sources,
            validation_status=validation_status,
        )

    except OutputGuardrailError as error:

        if str(error) == SENSITIVE_OUTPUT_MESSAGE:

            logger.warning(
                "Response blocked by API output security guardrail."
            )

            return build_blocked_output_response()

        logger.warning(
            "Malformed response rejected by API output guardrail."
        )

        raise build_security_failure() from None

    except Exception as error:

        logger.error(
            "API response processing failed. Error type: %s",
            type(error).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail=INTERNAL_ERROR_MESSAGE,
        ) from None

    return response
