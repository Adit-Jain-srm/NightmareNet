"""Exercise the drift check against JSON rewritten by Release Please."""

import sys

import pytest

from scripts import export_openapi


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    path = tmp_path / "openapi.json"
    monkeypatch.setattr(sys, "argv", ["export_openapi.py", "--check", "-o", str(path)])
    monkeypatch.setattr(
        export_openapi,
        "build_spec",
        lambda: {
            "info": {"title": "API — example", "version": "0.6.1"},
            "minimum": 0.0,
            "default": 5e-5,
        },
    )
    return path


def test_check_accepts_equivalent_release_json(snapshot):
    snapshot.write_text(
        '{"info":{"title":"API — example","version":"0.6.1"},"minimum":0,"default":0.00005}',
        encoding="utf-8",
    )
    assert export_openapi.main() == 0


@pytest.mark.parametrize(
    "change",
    [
        ('"0.6.1"', '"0.6.0"'),
        ('"minimum": 0.0', '"minimum": false'),
        ("5e-05", "0.00006"),
        ('"minimum": 0.0', '"minimum": 1, "minimum": 0'),
        ('"minimum": 0.0', '"minimum":'),
    ],
)
def test_check_rejects_drift_and_invalid_json(snapshot, change):
    original = export_openapi.dump_spec(export_openapi.build_spec())
    snapshot.write_text(original.replace(*change), encoding="utf-8")
    assert export_openapi.main() == 1
