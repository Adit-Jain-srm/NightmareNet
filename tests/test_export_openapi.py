"""Exercise the drift check against JSON rewritten by Release Please."""

import json
import sys

import pytest
import yaml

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


@pytest.fixture
def dual_snapshot(tmp_path, monkeypatch):
    json_path = tmp_path / "openapi.json"
    yaml_path = tmp_path / "openapi.yaml"
    monkeypatch.setattr(export_openapi, "DEFAULT_OUT", json_path)
    monkeypatch.setattr(export_openapi, "DEFAULT_YAML_OUT", yaml_path)
    monkeypatch.setattr(sys, "argv", ["export_openapi.py"])
    spec = {
        "info": {"title": "Example", "version": "1.0"},
        "paths": {
            "/example": {
                "get": {
                    "responses": {
                        "200": {
                            "description": "OK",
                            "content": {
                                "application/json": {
                                    "example": {"enabled": False, "items": [None, "on", 0.5]}
                                }
                            },
                        },
                        "422": {"description": "Unprocessable Entity"},
                    }
                }
            }
        },
    }
    monkeypatch.setattr(export_openapi, "build_spec", lambda: spec)
    return json_path, yaml_path, spec


def test_default_export_is_stable_and_formats_have_parity(dual_snapshot):
    json_path, yaml_path, spec = dual_snapshot
    assert export_openapi.main() == 0
    first = (json_path.read_bytes(), yaml_path.read_bytes())
    assert export_openapi.main() == 0
    assert first == (json_path.read_bytes(), yaml_path.read_bytes())
    assert json.loads(json_path.read_text()) == yaml.safe_load(yaml_path.read_text()) == spec


@pytest.mark.parametrize("format_name", ["json", "yaml"])
def test_default_check_detects_drift_and_regeneration_fixes_it(
    dual_snapshot, monkeypatch, format_name
):
    json_path, yaml_path, _ = dual_snapshot
    assert export_openapi.main() == 0
    path = json_path if format_name == "json" else yaml_path
    path.write_text(path.read_text().replace("Unprocessable Entity", "changed"))
    monkeypatch.setattr(sys, "argv", ["export_openapi.py", "--check"])
    assert export_openapi.main() == 1
    monkeypatch.setattr(sys, "argv", ["export_openapi.py"])
    assert export_openapi.main() == 0
    monkeypatch.setattr(sys, "argv", ["export_openapi.py", "--check"])
    assert export_openapi.main() == 0


@pytest.mark.parametrize("content", ["info: [", "info: 1\ninfo: 2\n"])
def test_check_rejects_invalid_or_duplicate_yaml(dual_snapshot, monkeypatch, content):
    _, yaml_path, _ = dual_snapshot
    assert export_openapi.main() == 0
    yaml_path.write_text(content)
    monkeypatch.setattr(sys, "argv", ["export_openapi.py", "--check"])
    assert export_openapi.main() == 1


def test_default_check_requires_yaml(dual_snapshot, monkeypatch):
    _, yaml_path, _ = dual_snapshot
    assert export_openapi.main() == 0
    yaml_path.unlink()
    monkeypatch.setattr(sys, "argv", ["export_openapi.py", "--check"])
    assert export_openapi.main() == 1


def test_explicit_output_preserves_json_only_behavior(dual_snapshot, monkeypatch):
    json_path, yaml_path, _ = dual_snapshot
    monkeypatch.setattr(sys, "argv", ["export_openapi.py", "-o", str(json_path)])
    assert export_openapi.main() == 0
    assert json_path.exists()
    assert not yaml_path.exists()
    monkeypatch.setattr(sys, "argv", ["export_openapi.py", "--check", "-o", str(json_path)])
    assert export_openapi.main() == 0


def test_explicit_yaml_output_supports_export_and_check(dual_snapshot, monkeypatch):
    json_path, yaml_path, _ = dual_snapshot
    argv = ["export_openapi.py", "-o", str(json_path), "--yaml-output", str(yaml_path)]
    monkeypatch.setattr(sys, "argv", argv)
    assert export_openapi.main() == 0
    monkeypatch.setattr(sys, "argv", [*argv, "--check"])
    assert export_openapi.main() == 0


def test_yaml_check_distinguishes_booleans_from_numbers():
    assert export_openapi._parse_yaml_for_check("value: false") != (
        export_openapi._parse_yaml_for_check("value: 0")
    )


def test_upload_schema_normalization_is_stable_across_dependency_versions():
    field = {"type": "string", "contentMediaType": "application/octet-stream", "title": "File"}
    spec = {"components": {"schemas": {"Upload": {"properties": {"file": field}}}}}
    normalized = export_openapi._normalize_descriptions(spec)
    expected = {**field, "format": "binary"}
    assert normalized["components"]["schemas"]["Upload"]["properties"]["file"] == expected
    assert "format" not in field
    field["format"] = "binary"
    assert export_openapi._normalize_descriptions(spec) == normalized
    assert export_openapi._normalize_descriptions(normalized) == normalized


def test_normalization_preserves_other_media_types_and_explicit_formats():
    fields = [
        {"type": "string", "contentMediaType": "text/plain"},
        {"type": "string", "contentMediaType": "application/octet-stream", "format": "byte"},
    ]
    assert export_openapi._normalize_descriptions(fields) == fields


def test_committed_formats_match_live_schema():
    spec = export_openapi.build_spec()
    assert (
        export_openapi._parse_for_check(export_openapi.DEFAULT_OUT.read_text(encoding="utf-8"))
        == export_openapi._parse_yaml_for_check(
            export_openapi.DEFAULT_YAML_OUT.read_text(encoding="utf-8")
        )
        == export_openapi._parse_for_check(export_openapi.dump_spec(spec))
    )
