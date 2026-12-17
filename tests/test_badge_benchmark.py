"""Fast unit tests for the opt-in HTTP badge benchmark helpers."""

import xml.etree.ElementTree as ET

import pytest

from scripts.benchmark_badge_latency import (
    EXPECTED_CACHE_CONTROL,
    percentile_ms,
    validate_badge_response,
    write_history_fixtures,
)


def test_percentile_ms_interpolates_sorted_latency_samples() -> None:
    assert percentile_ms([3_000_000, 1_000_000, 2_000_000], 50) == 2.0
    assert percentile_ms([1_000_000, 3_000_000], 95) == pytest.approx(2.9)


def test_percentile_ms_rejects_invalid_samples_and_percentiles() -> None:
    with pytest.raises(ValueError, match="(?i)at least one"):
        percentile_ms([], 95)
    with pytest.raises(ValueError, match="between 0 and 100"):
        percentile_ms([1_000_000], 101)
    with pytest.raises(ValueError, match="between 0 and 100"):
        percentile_ms([1_000_000], float("nan"))


def test_history_fixtures_have_repeatable_completed_and_active_counts(tmp_path) -> None:
    summary = write_history_fixtures(tmp_path, history_size=10)

    assert summary == {"total": 10, "completed": 8, "in_progress": 2}
    assert len(list(tmp_path.glob("*.json"))) == 10


def test_history_fixtures_require_both_run_statuses(tmp_path) -> None:
    with pytest.raises(ValueError, match="at least 2"):
        write_history_fixtures(tmp_path, history_size=1)


def test_response_validation_checks_svg_and_cache_contract() -> None:
    svg = b'<svg xmlns="http://www.w3.org/2000/svg"></svg>'
    validate_badge_response(
        200,
        {"Content-Type": "image/svg+xml; charset=utf-8", "Cache-Control": EXPECTED_CACHE_CONTROL},
        svg,
    )
    assert ET.fromstring(svg).tag.endswith("svg")


def test_response_validation_rejects_missing_cache_header() -> None:
    with pytest.raises(RuntimeError, match="Cache-Control"):
        validate_badge_response(
            200,
            {"Content-Type": "image/svg+xml"},
            b'<svg xmlns="http://www.w3.org/2000/svg"></svg>',
        )
