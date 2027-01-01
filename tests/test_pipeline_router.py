"""Regression tests for the extracted standalone pipeline, upload, and run router."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from nightmarenet.api.app import app  # noqa: E402

client = TestClient(app)


def test_pipeline_router_does_not_import_app():
    """Avoid app-to-router-to-app circular imports."""
    pipeline_path = Path(__file__).resolve().parents[1] / "nightmarenet" / "api" / "pipeline.py"
    tree = ast.parse(pipeline_path.read_text(encoding="utf-8"))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("nightmarenet.api.app")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert not module.startswith("nightmarenet.api.app")


class TestPipelineLifecycleFlow:
    """Follow one fixture through upload, create, status, cancel, report, history, and WS."""

    def test_upload_create_status_cancel_report_history_and_ws(self):
        # 1. Upload dataset text
        upload_resp = client.post(
            "/api/v1/upload/text",
            files={"file": ("sample.txt", b"Clean training sample line.", "text/plain")},
        )
        assert upload_resp.status_code == 200
        uploaded_text = upload_resp.json()["text_content"]

        # Shared runner state for lifecycle verification
        state = {
            "run_id": "run-lifecycle-1",
            "status": "running",
            "is_running": True,
            "current_cycle": 1,
            "total_cycles": 1,
            "current_phase": "wake",
            "progress_pct": 25.0,
            "has_report": False,
        }
        metrics = SimpleNamespace(report_md=None, comparison=None)
        fake_runner = MagicMock()
        fake_runner.run_id = state["run_id"]
        fake_runner.pipeline = SimpleNamespace(metrics=metrics)
        fake_runner.status.side_effect = lambda: dict(state)

        def _cancel():
            state["status"] = "cancelled"
            state["is_running"] = False

        fake_runner.cancel.side_effect = _cancel

        with (
            patch("nightmarenet.pipeline.Pipeline"),
            patch("nightmarenet.pipeline_runner.PipelineRunner", return_value=fake_runner),
            patch("nightmarenet.pipeline_runner.register_runner"),
            patch("nightmarenet.pipeline_runner.get_runner", return_value=fake_runner),
            patch(
                "nightmarenet.pipeline_runner.list_all_runs",
                side_effect=lambda include_historical=True: [dict(state)],
            ),
        ):
            # 2. Create pipeline run
            create_resp = client.post(
                "/api/v1/pipeline/create",
                json={"source_type": "text", "text_content": uploaded_text},
            )
            assert create_resp.status_code == 200
            assert create_resp.json()["run_id"] == "run-lifecycle-1"
            assert create_resp.json()["is_running"] is True

            # 3. Poll status
            status_resp = client.get("/api/v1/pipeline/run-lifecycle-1/status")
            assert status_resp.status_code == 200
            assert status_resp.json()["current_phase"] == "wake"

            # 4. Report before evaluation completes -> 400
            early_report = client.get("/api/v1/pipeline/run-lifecycle-1/report")
            assert early_report.status_code == 400

            # 5. Cancel running pipeline
            cancel_resp = client.post("/api/v1/pipeline/run-lifecycle-1/cancel")
            assert cancel_resp.status_code == 200
            assert cancel_resp.json()["status"] == "cancelled"
            assert cancel_resp.json()["is_running"] is False

            # 6. History reflects the run
            history_resp = client.get("/api/v1/pipeline/runs?offset=0&limit=10")
            assert history_resp.status_code == 200
            assert history_resp.json()["total"] == 1
            assert history_resp.json()["runs"][0]["run_id"] == "run-lifecycle-1"

            # 7. Report once populated -> 200
            metrics.report_md = "# Evaluation Report"
            metrics.comparison = {"robustness_delta": 0.12}
            state["has_report"] = True
            report_resp = client.get("/api/v1/pipeline/run-lifecycle-1/report")
            assert report_resp.status_code == 200
            assert report_resp.json()["report_md"] == "# Evaluation Report"

            # 8. WebSocket streams final status and complete event cleanly
            with client.websocket_connect("/ws/runs/run-lifecycle-1") as ws:
                msg = ws.receive_json()
                assert msg["run_id"] == "run-lifecycle-1"
                assert msg["is_running"] is False
                complete = ws.receive_json()
                assert complete == {"event": "complete", "run_id": "run-lifecycle-1"}
