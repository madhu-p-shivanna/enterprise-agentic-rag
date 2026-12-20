"""Centralized REST API authentication and access control."""

import logging
import secrets
from typing import Annotated

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from app import config


logger = logging.getLogger(__name__)


# ==========================================
# 1. Authentication configuration
# ==========================================

API_KEY_HEADER_NAME = "X-API-Key"

AUTHENTICATION_ERROR_MESSAGE = (
    "Invalid or missing application API key."
)

AUTHENTICATION_UNAVAILABLE_MESSAGE = (
    "Application authentication is unavailable."
)


# ==========================================
# 2. FastAPI security scheme
# ==========================================

api_key_header = APIKeyHeader(
    name=API_KEY_HEADER_NAME,
    scheme_name="ApplicationAPIKey",
    description=(
        "Enter your application API key to access "
        "protected REST API endpoints."
    ),
    auto_error=False,
)


# ==========================================
# 3. Sanitized authentication errors
# ==========================================

def build_authentication_error() -> HTTPException:
    """Return a generic unauthorized response."""

    return HTTPException(
        status_code=401,
        detail=AUTHENTICATION_ERROR_MESSAGE,
        headers={
            "WWW-Authenticate": "APIKey",
        },
    )


def build_authentication_unavailable() -> HTTPException:
    """Return a sanitized authentication service error."""

    return HTTPException(
        status_code=503,
        detail=AUTHENTICATION_UNAVAILABLE_MESSAGE,
    )


# ==========================================
# 4. Centralized authentication dependency
# ==========================================

async def require_api_key(
    request: Request,
    api_key: Annotated[
        str | None,
        Security(api_key_header),
    ],
) -> None:
    """Require a valid application API key."""

    # Layer 1: Validate server configuration.
    try:

        config.validate_app_api_key_config()

        configured_key = config.APP_API_KEY

    except Exception:

        logger.error(
            "Application authentication configuration "
            "is unavailable or invalid."
        )

        raise build_authentication_unavailable() from None

    # Layer 2: Validate submitted credentials.
    try:

        submitted_headers = request.headers.getlist(
            API_KEY_HEADER_NAME
        )

        credential_valid = (
            len(submitted_headers) == 1
            and isinstance(api_key, str)
            and bool(api_key)
            and api_key.isascii()
            and api_key == api_key.strip()
            and len(api_key) == len(configured_key)
        )

        # Layer 3: Constant-time credential comparison.
        authenticated = (
            credential_valid
            and secrets.compare_digest(
                api_key,
                configured_key,
            )
        )

    except Exception:

        logger.error(
            "Application authentication processing failed."
        )

        raise build_authentication_unavailable() from None

    # Layer 4: Reject unauthorized requests.
    if not authenticated:

        logger.warning(
            "Application API authentication rejected."
        )

        raise build_authentication_error() from None

    # Authentication succeeded.
    # Never return or log credential values.
    return None