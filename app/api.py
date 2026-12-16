"""FastAPI application for Enterprise Agentic RAG."""

import asyncio
import logging

from fastapi import FastAPI, HTTPException

from app.config import APP_NAME, APP_VERSION
from app.schemas import (
    HealthResponse,
    QuestionRequest,
    QuestionResponse,
)
from graph.rag_graph import rag_graph


logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 90.0


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description=(
        "REST API for the Enterprise Agentic RAG "
        "and AI Knowledge Automation Platform."
    ),
)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
)
async def health_check() -> HealthResponse:
    """Check whether the API service is running."""
    return HealthResponse(
        status="healthy",
        service=APP_NAME,
        version=APP_VERSION,
    )


@app.post(
    "/ask",
    response_model=QuestionResponse,
    tags=["Question Answering"],
)
async def ask_question(
    request: QuestionRequest,
) -> QuestionResponse:
    """Process a question using the asynchronous LangGraph workflow."""

    try:
        result = await asyncio.wait_for(
            rag_graph.ainvoke(
                {"question": request.question}
            ),
            timeout=REQUEST_TIMEOUT_SECONDS,
        )

        return QuestionResponse(
            question=request.question,
            intent=result["intent"],
            answer=result["answer"],
            sources=result["sources"],
            validation_status=result["validation_status"],
        )

    except TimeoutError:
        logger.warning("Question processing timed out.")

        raise HTTPException(
            status_code=504,
            detail=(
                "Question processing timed out. "
                "Please try again."
            ),
        ) from None

    except Exception as error:
        logger.error(
            "Question processing failed. Error type: %s",
            type(error).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "An internal error occurred while processing "
                "your question. Please try again."
            ),
        ) from None
