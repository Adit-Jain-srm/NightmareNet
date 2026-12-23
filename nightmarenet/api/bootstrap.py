"""Application startup and middleware registration for the standalone API."""

import logging
import os
from pathlib import Path
from typing import Any

try:
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    from slowapi.errors import RateLimitExceeded
    from slowapi.middleware import SlowAPIMiddleware

    from nightmarenet.api.auth import APIKeyMiddleware
    from nightmarenet.api.constants import limiter
except ImportError as exc:
    raise ImportError(
        "FastAPI dependencies not installed. Install with: pip install nightmarenet[api]"
    ) from exc

from nightmarenet import __version__
from nightmarenet.api.versioning import (  # noqa: E402
    API_VERSION_HEADER,
    API_VERSION_VALUE,
    get_deprecation_headers,
)
from nightmarenet.utils.telemetry import get_tracer  # noqa: E402

logger = logging.getLogger(__name__)


def _load_persisted_runs() -> None:
    """Load persisted pipeline runs from disk on startup."""
    try:
        from nightmarenet.pipeline_runner import load_persisted_runs

        load_persisted_runs()
        logger.info("Loaded persisted pipeline runs from disk")
    except Exception:
        logger.debug("Failed to load persisted runs", exc_info=True)


async def _startup_logging() -> None:
    """Initialize logging from the repository's default config on startup."""
    import yaml

    from nightmarenet.utils.logging_config import setup_logging_from_config

    config_path = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file) or {}
        setup_logging_from_config(config)
        logger.info("Logging initialized from config: %s", config_path)


async def _rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """Format rate-limit exceptions as the public API response."""
    return JSONResponse(
        status_code=429,
        content={"error": "Rate limit exceeded", "detail": str(exc.detail)},
    )


def create_app() -> FastAPI:
    """Create the unconfigured standalone API application."""
    return FastAPI(
        title="NightmareNet API",
        description=(
            "Autonomous AI Self-Improvement Platform — Dream & Nightmare Distortion Service"
        ),
        version=__version__,
        docs_url="/docs",
        redoc_url="/redoc",
        on_startup=[_load_persisted_runs],
    )


def register_startup(app: FastAPI) -> None:
    """Register startup work in its existing execution order."""
    app.add_event_handler("startup", _startup_logging)


def register_telemetry(app: FastAPI) -> None:
    """Register request telemetry before the remaining API middleware."""

    @app.middleware("http")
    async def telemetry_middleware(request: Request, call_next: Any):
        tracer = get_tracer()
        with tracer.start_as_current_span(f"{request.method} {request.url.path}") as span:
            span.set_attribute("http.method", request.method)
            span.set_attribute("http.target", request.url.path)
            try:
                response = await call_next(request)
                span.set_attribute("http.status_code", response.status_code)
                return response
            except Exception as exc:
                span.record_exception(exc)
                raise


def register_rate_limiting(app: FastAPI) -> None:
    """Configure the shared limiter, middleware and public error response."""
    limiter.enabled = os.environ.get("RATELIMIT_ENABLED", "true").lower() not in (
        "false",
        "0",
        "off",
        "no",
    )
    app.state.limiter = limiter
    app.add_middleware(SlowAPIMiddleware)  # type: ignore[arg-type]
    app.add_exception_handler(RateLimitExceeded, _rate_limit_handler)


def register_authentication(app: FastAPI) -> None:
    """Register API-key authentication middleware."""
    app.add_middleware(APIKeyMiddleware)  # type: ignore[arg-type]


def register_cors(app: FastAPI) -> None:
    """Register CORS with the configured origin allow-list."""
    origins = [
        value.strip()
        for value in os.environ.get("NIGHTMARENET_CORS_ORIGINS", "").split(",")
        if value.strip()
    ]
    if not origins:
        logger.warning(
            "CORS not configured - cross-origin requests will be blocked. "
            "Set NIGHTMARENET_CORS_ORIGINS environment variable to allow specific origins."
        )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )


def register_api_versioning(app: FastAPI) -> None:
    """Attach API version and deprecation headers to responses."""

    @app.middleware("http")
    async def add_api_version_header(request: Request, call_next: Any):
        response = await call_next(request)
        response.headers[API_VERSION_HEADER] = API_VERSION_VALUE
        response.headers["X-API-Version"] = __version__
        for name, value in get_deprecation_headers(request.scope.get("endpoint")).items():
            response.headers[name] = value
        return response
