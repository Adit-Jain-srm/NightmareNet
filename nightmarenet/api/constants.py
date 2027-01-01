"""Shared constants and configuration for NightmareNet API.

Centralizes values that are used across multiple API modules to avoid
duplication and ensure consistency.
"""

import os
from typing import Any

from slowapi import Limiter
from slowapi.util import get_remote_address

# --- File paths ---
WEBHOOKS_FILE_PATH: str = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "data",
    "webhooks.json",
)

# --- Shared rate limiter ---
limiter = Limiter(key_func=get_remote_address)

RATE_LIMIT_HEADERS = {
    "X-RateLimit-Limit": {
        "description": "The maximum number of requests allowed in the current period",
        "schema": {"type": "integer"},
    },
    "X-RateLimit-Remaining": {
        "description": "The number of requests remaining in the current period",
        "schema": {"type": "integer"},
    },
    "X-RateLimit-Reset": {
        "description": "Seconds remaining until the rate limit resets",
        "schema": {"type": "integer"},
    },
}


def rate_limit_response(rate_limit_error_model: type) -> dict[str, Any]:
    """Build a 429 OpenAPI response spec using the given error schema model."""
    return {
        "model": rate_limit_error_model,
        "description": "Too Many Requests",
        "headers": {
            "Retry-After": {
                "description": "Seconds to wait before making a new request",
                "schema": {"type": "integer"},
            },
            **RATE_LIMIT_HEADERS,
        },
    }
