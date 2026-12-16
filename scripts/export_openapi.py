#!/usr/bin/env python3
"""Export the FastAPI OpenAPI schema to docs/api/openapi.json and openapi.yaml.

Usage:
    python scripts/export_openapi.py
    python scripts/export_openapi.py --check
    make openapi
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "docs" / "api" / "openapi.json"
DEFAULT_YAML_OUT = DEFAULT_OUT.with_suffix(".yaml")


def _pyproject_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if not match:
        raise SystemExit("Could not find version in pyproject.toml")
    return match.group(1)


def _normalize_descriptions(obj):
    if isinstance(obj, dict):
        # FastAPI/Pydantic versions differ on whether UploadFile includes this
        # OpenAPI format alongside its binary media type. Preserve the explicit
        # binary format used by existing schema consumers on every version.
        if (
            obj.get("type") == "string"
            and obj.get("contentMediaType") == "application/octet-stream"
        ):
            obj = {"format": "binary", **obj}
        new_obj = {}
        for k, v in obj.items():
            if (
                k == "422"
                and isinstance(v, dict)
                and v.get("description") == "Unprocessable Content"
            ):
                v = {**v, "description": "Unprocessable Entity"}
            elif k == "413" and isinstance(v, dict) and v.get("description") == "Content Too Large":
                v = {**v, "description": "Request Entity Too Large"}
            new_obj[k] = _normalize_descriptions(v)
        return new_obj
    elif isinstance(obj, list):
        return [_normalize_descriptions(x) for x in obj]
    return obj


def build_spec() -> dict:
    from nightmarenet import __version__
    from nightmarenet.api.app import app

    spec = app.openapi()
    pkg_version = _pyproject_version()
    if __version__ != pkg_version:
        raise SystemExit(
            f"nightmarenet.__version__ ({__version__}) != pyproject.toml ({pkg_version})"
        )
    if spec.get("info", {}).get("version") != pkg_version:
        raise SystemExit(
            f"OpenAPI info.version ({spec.get('info', {}).get('version')}) "
            f"!= pyproject.toml ({pkg_version})"
        )
    return _normalize_descriptions(spec)


def dump_spec(spec: dict, *, as_yaml: bool = False) -> str:
    if as_yaml:
        # Round-trip through JSON so both formats use the same JSON-compatible values.
        return yaml.safe_dump(json.loads(json.dumps(spec)), sort_keys=True, allow_unicode=True)
    return json.dumps(spec, indent=2, sort_keys=True) + "\n"


def _parse_yaml_for_check(text: str) -> object:
    class UniqueKeyLoader(yaml.SafeLoader):
        pass

    def mapping(loader, node):
        pairs = loader.construct_pairs(node, deep=True)
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate object key")
        return result

    UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    return _parse_for_check(json.dumps(yaml.load(text, Loader=UniqueKeyLoader)))


def _parse_for_check(text: str) -> object:
    """Release Please rewrites JSON escapes and numbers when bumping info.version."""

    def number(token: str) -> tuple[Decimal]:
        # Treat 1 and 1.0 alike, while keeping both distinct from JSON true.
        return (Decimal(token),)

    def unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate object key")
        return obj

    return json.loads(text, parse_int=number, parse_float=number, object_pairs_hook=unique_keys)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="JSON output path; when supplied, only JSON is exported unless --yaml-output is set",
    )
    parser.add_argument("--yaml-output", type=Path, help="optional YAML output path")
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if committed spec differs from the live schema",
    )
    args = parser.parse_args()

    try:
        spec = build_spec()
    except ImportError as exc:
        print(
            f"Failed to import API app (install with: pip install -e '.[api]'): {exc}",
            file=sys.stderr,
        )
        return 1

    outputs = [(args.output or DEFAULT_OUT, False)]
    if args.yaml_output is not None or args.output is None:
        outputs.append((args.yaml_output or DEFAULT_YAML_OUT, True))

    failed = False
    for output, as_yaml in outputs:
        text = dump_spec(spec, as_yaml=as_yaml)
        if not args.check:
            output.parent.mkdir(parents=True, exist_ok=True)
            with open(output, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            print(f"Wrote {output}")
            continue
        if not output.exists():
            print(f"Missing committed spec: {output}", file=sys.stderr)
            print("Run: python scripts/export_openapi.py", file=sys.stderr)
            failed = True
            continue
        committed = output.read_text(encoding="utf-8")
        try:
            parse = _parse_yaml_for_check if as_yaml else _parse_for_check
            matches = parse(committed) == parse(text)
        except (ValueError, TypeError, yaml.YAMLError) as exc:
            print(f"Invalid OpenAPI schema in {output}: {exc}", file=sys.stderr)
            failed = True
            continue
        if not matches:
            import difflib

            diff = difflib.unified_diff(
                committed.splitlines(keepends=True),
                text.splitlines(keepends=True),
                fromfile=str(output),
                tofile="generated",
            )
            print(
                f"OpenAPI drift detected: {output} is out of date.",
                file=sys.stderr,
            )
            print("".join(diff), file=sys.stderr)
            print("Run: make openapi  (or python scripts/export_openapi.py)", file=sys.stderr)
            failed = True
            continue
        print(f"OpenAPI spec is up to date: {output}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
