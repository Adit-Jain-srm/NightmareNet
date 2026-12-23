"""Import-safety checks for standalone and hosted API composition."""

import os
import subprocess
import sys

import pytest

pytest.importorskip("fastapi")


@pytest.mark.parametrize(
    "module_name",
    [
        "nightmarenet.api.routes",
        "nightmarenet.api.app",
        "nightmarenet_server.app",
    ],
)
def test_api_modules_import_in_fresh_process(module_name: str) -> None:
    """Route and application modules load without circular imports."""
    result = subprocess.run(
        [sys.executable, "-c", f"import importlib; importlib.import_module({module_name!r})"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
        env=os.environ.copy(),
    )

    assert result.returncode == 0, result.stderr
