"""Compatibility imports for the shared core API rate-limit policy.

The policy and middleware live in :mod:`nightmarenet.api.rate_limiting` so the
standalone and hosted applications enforce the same tiers and counters.
"""

from nightmarenet.api.rate_limiting import (
    TIER_MAPPINGS,
    TIERS,
    RateLimitingMiddleware,
    clear_rate_limits,
    enforce_rate_limit,
    get_rate_limit_tier,
    get_redis_client,
)

__all__ = [
    "TIER_MAPPINGS",
    "TIERS",
    "RateLimitingMiddleware",
    "clear_rate_limits",
    "enforce_rate_limit",
    "get_rate_limit_tier",
    "get_redis_client",
]
