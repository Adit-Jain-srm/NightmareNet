import asyncio
from unittest import mock

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from nightmarenet.api.rate_limiting import (
    RateLimitingMiddleware,
    clear_rate_limits,
    enforce_rate_limit,
    get_rate_limit_tier,
)


@pytest.fixture(autouse=True)
def clean_limits():
    clear_rate_limits()
    yield
    clear_rate_limits()


@pytest.fixture
def test_app():
    app = FastAPI()

    app.add_middleware(RateLimitingMiddleware)

    # ── Test routes matching mappings ──
    @app.get("/api/v1/health")
    def health():
        return {"status": "ok"}

    @app.post("/api/v1/auth/login")
    def login():
        return {"status": "logged_in"}

    @app.post("/api/v1/pipeline/123/cancel")
    def cancel_pipeline():
        return {"status": "created"}

    @app.get("/api/v1/pipeline/runs")
    def list_runs():
        return {"status": "runs_list"}

    @app.get("/api/v1/pipeline/123/status")
    def pipeline_status():
        return {"status": "running"}

    return app


def test_unlimited_endpoint_never_rate_limits(test_app):
    client = TestClient(test_app)

    # Make multiple requests to unlimited endpoint
    for _ in range(10):
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        # Headers should be present and indicate unlimited
        assert response.headers["X-RateLimit-Limit"] == "999999"
        assert response.headers["X-RateLimit-Remaining"] == "999999"
        assert response.headers["X-RateLimit-Reset"] == "0"


def test_strict_endpoint_enforces_limit_and_returns_429(test_app):
    client = TestClient(test_app)

    # STRICT limit is 5 requests per minute
    for i in range(5):
        response = client.post("/api/v1/auth/login")
        assert response.status_code == 200
        assert response.headers["X-RateLimit-Limit"] == "5"
        assert int(response.headers["X-RateLimit-Remaining"]) == 4 - i
        assert int(response.headers["X-RateLimit-Reset"]) > 0

    # 6th request should fail with 429
    response = client.post("/api/v1/auth/login")
    assert response.status_code == 429
    assert response.headers["X-RateLimit-Limit"] == "5"
    assert response.headers["X-RateLimit-Remaining"] == "0"
    assert int(response.headers["X-RateLimit-Reset"]) > 0
    assert "Retry-After" in response.headers

    # Body matches RateLimitError schema
    data = response.json()
    assert data["error"] == "Rate limit exceeded"
    assert "Too many requests" in data["detail"]


def test_moderate_endpoint_enforces_limit(test_app):
    client = TestClient(test_app)

    # MODERATE limit is 30 requests per minute
    # Let's perform 30 requests successfully
    for i in range(30):
        response = client.post("/api/v1/pipeline/123/cancel")
        assert response.status_code == 200
        assert response.headers["X-RateLimit-Limit"] == "30"
        assert int(response.headers["X-RateLimit-Remaining"]) == 29 - i

    # 31st request should be rate limited
    response = client.post("/api/v1/pipeline/123/cancel")
    assert response.status_code == 429
    assert response.headers["X-RateLimit-Limit"] == "30"
    assert response.headers["X-RateLimit-Remaining"] == "0"


def test_generous_endpoint_enforces_limit(test_app):
    client = TestClient(test_app)

    # Status reads use the GENEROUS tier (120 requests per minute).
    response = client.get("/api/v1/pipeline/123/status")
    assert response.status_code == 200
    assert response.headers["X-RateLimit-Limit"] == "120"
    assert response.headers["X-RateLimit-Remaining"] == "119"


def test_shared_policy_classifies_routes_by_operation():
    assert get_rate_limit_tier("/api/v1/pipeline/create", "POST") == "STRICT"
    assert get_rate_limit_tier("/api/v1/pipeline/123/cancel", "POST") == "MODERATE"


def test_in_memory_fallback_when_redis_fails():
    # Mock redis connection failure or get_redis_client returning client that fails
    mock_redis = mock.MagicMock()
    mock_redis.pipeline.side_effect = Exception("Redis connection refused")

    target_path = "nightmarenet.api.rate_limiting.get_redis_client"
    with mock.patch(target_path, return_value=mock_redis):
        mock_req = mock.MagicMock(spec=Request)
        mock_req.headers = {"X-API-Key": "test_key"}
        mock_req.client = mock.MagicMock(host="127.0.0.1")

        # Enforce rate limit should fall back to in-memory and succeed
        exceeded, headers = asyncio.run(enforce_rate_limit(mock_req, "STRICT"))
        assert exceeded is False
        assert headers["X-RateLimit-Limit"] == "5"
        assert headers["X-RateLimit-Remaining"] == "4"


def test_credentials_are_not_stored_in_counter_keys():
    from nightmarenet.api.rate_limiting import _in_memory_db

    for credential_header, credential in (
        ("X-API-Key", "secret-api-key-value"),
        ("Authorization", "Bearer secret-bearer-value"),
    ):
        request = mock.MagicMock(spec=Request)
        request.headers = {credential_header: credential}
        request.client = mock.MagicMock(host="127.0.0.1")
        with mock.patch("nightmarenet.api.rate_limiting.get_redis_client", return_value=None):
            asyncio.run(enforce_rate_limit(request, "STRICT"))

    serialized_keys = " ".join(_in_memory_db)
    assert "secret-api-key-value" not in serialized_keys
    assert "secret-bearer-value" not in serialized_keys
