"""Standalone pipeline, dataset upload, run management, and WebSocket routes.

No ``from __future__ import annotations`` here — FastAPI ``Body(...)`` + Pydantic v2
requires runtime-evaluated annotations.
"""

import asyncio
import json
import logging
import os
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query, Request, UploadFile
from starlette.websockets import WebSocket, WebSocketDisconnect

from nightmarenet.api.constants import WEBHOOKS_FILE_PATH, limiter, rate_limit_response
from nightmarenet.api.schemas import (
    ErrorResponse,
    PipelineCreateRequest,
    PipelineReportResponse,
    PipelineRunsListResponse,
    PipelineStatusResponse,
    RateLimitError,
    UploadResponse,
)
from nightmarenet.utils.telemetry import get_tracer

logger = logging.getLogger(__name__)

router = APIRouter()

_RATE_LIMIT_RESPONSE = rate_limit_response(RateLimitError)

# --- File Upload ---

_ALLOWED_EXTENSIONS = {".txt", ".csv", ".json"}
_MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB


@router.post(
    "/api/v1/upload/text",
    response_model=UploadResponse,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        429: _RATE_LIMIT_RESPONSE,
        500: {"model": ErrorResponse},
    },
    tags=["Upload"],
)
@limiter.limit("30/minute")
async def upload_text_file(request: Request, file: UploadFile) -> UploadResponse:
    """Upload a text file for processing through the distortion pipeline."""
    try:
        filename = file.filename or "unknown"
        ext = os.path.splitext(filename)[1].lower()
        if ext not in _ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported file type '{ext}'. "
                    f"Allowed: {', '.join(sorted(_ALLOWED_EXTENSIONS))}"
                ),
            )

        content_bytes = await file.read()
        if len(content_bytes) > _MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File too large ({len(content_bytes)} bytes). Max: {_MAX_UPLOAD_BYTES}.",
            )

        try:
            text_content = content_bytes.decode("utf-8")
        except UnicodeDecodeError as ue:
            raise HTTPException(
                status_code=400,
                detail="File must be valid UTF-8 text.",
            ) from ue

        words = text_content.split()
        lines = text_content.splitlines()
        preview = text_content[:500] + ("..." if len(text_content) > 500 else "")

        return UploadResponse(
            filename=filename,
            file_type=ext,
            text_content=text_content,
            char_count=len(text_content),
            word_count=len(words),
            line_count=len(lines),
            preview=preview,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("File upload failed: %s", e)
        raise HTTPException(
            status_code=500,
            detail="Internal error during file upload",
        ) from None


# ===================================================================
# Pipeline Endpoints
# ===================================================================

_PIPELINE_BODY = Body(...)


@router.post(
    "/api/v1/pipeline/create",
    response_model=PipelineStatusResponse,
    responses={
        400: {"model": ErrorResponse},
        429: _RATE_LIMIT_RESPONSE,
        500: {"model": ErrorResponse},
    },
    summary="Create and start an E2E pipeline run",
    tags=["pipeline"],
)
@limiter.limit("5/minute")
async def create_pipeline(
    request: Request,
    body: PipelineCreateRequest = _PIPELINE_BODY,
) -> PipelineStatusResponse:
    """Create a new pipeline, ingest data, and start training.

    The data source is validated before the runner is constructed and
    registered, so an invalid request never leaves a stale runner behind.
    """
    from nightmarenet.pipeline import Pipeline
    from nightmarenet.pipeline_runner import (
        PipelineRunner,
        register_runner,
    )

    # Build config from request
    config: dict[str, Any] = {
        "model": {
            "name": body.model_name,
            "type": body.model_type,
            "max_length": 128,
            "device": "auto",
        },
        "dataset": {
            "text_column": "text",
            "max_samples": body.max_samples,
        },
        "training": {
            "wake_epochs": body.wake_epochs,
            "dream_epochs": body.dream_epochs,
            "nightmare_epochs": body.nightmare_epochs,
            "num_cycles": body.num_cycles,
            "batch_size": body.batch_size,
            "learning_rate": body.learning_rate,
            "weight_decay": 0.01,
            "max_grad_norm": 1.0,
            "gradient_accumulation_steps": 1,
            "save_every_phase": False,
            "checkpoint_dir": "checkpoints",
            "log_dir": "logs",
        },
        "distortion": {
            "dream_strength": body.dream_strength,
            "nightmare_strength": body.nightmare_strength,
        },
        "compression": {
            "pruning_ratio": 0.2,
            "pruning_method": "magnitude",
        },
        "evaluation": {
            "metrics": ["recall", "hallucination"],
        },
        "tracking": {"backend": "none"},
        "seed": 42,
        "notifications": {
            "webhooks": (
                [{"url": wh.url, "events": wh.events} for wh in body.webhooks]
                if body.webhooks
                else []
            ),
        },
    }

    if os.path.exists(WEBHOOKS_FILE_PATH):
        try:
            with open(WEBHOOKS_FILE_PATH, encoding="utf-8") as f:
                data = json.load(f)
                config["notifications"]["webhooks"].extend(data.get("webhooks", []))
        except Exception as e:
            logger.error("Failed to read webhooks in create_pipeline: %s", e)

    # Validate the data source and build ingest kwargs before constructing the
    # pipeline or registering a runner, so an invalid request never leaves a
    # stale runner behind.
    ingest_kwargs: dict[str, Any] = {}
    if body.source_type == "urls":
        if not body.urls:
            raise HTTPException(400, "urls required when source_type='urls'")
        ingest_kwargs["urls"] = body.urls
    elif body.source_type == "huggingface":
        if not body.hf_dataset:
            raise HTTPException(400, "hf_dataset required")
        ingest_kwargs["hf_dataset"] = body.hf_dataset
        ingest_kwargs["hf_subset"] = body.hf_subset
    elif body.source_type == "text":
        if not body.text_content:
            raise HTTPException(400, "text_content required")
        ingest_kwargs["text_content"] = body.text_content
    else:
        raise HTTPException(400, f"Unknown source_type: {body.source_type}")

    tracer = get_tracer()

    with tracer.start_as_current_span("pipeline.create") as span:
        pipeline = Pipeline(config=config)
        runner = PipelineRunner(pipeline)

        span.set_attribute("pipeline.source_type", body.source_type)
        try:
            register_runner(runner)
        except RuntimeError as e:
            raise HTTPException(
                status_code=503,
                detail=str(e) or "Pipeline runner registry is at capacity",
            ) from e

    with tracer.start_as_current_span("pipeline.run"):
        runner.start(**ingest_kwargs)

    return PipelineStatusResponse(**runner.status())


@router.get(
    "/api/v1/pipeline/{run_id}/status",
    response_model=PipelineStatusResponse,
    responses={
        404: {"model": ErrorResponse},
        429: _RATE_LIMIT_RESPONSE,
        500: {"model": ErrorResponse},
    },
    summary="Get pipeline run status",
    tags=["pipeline"],
)
async def get_pipeline_status(run_id: str) -> PipelineStatusResponse:
    """Poll the current status and metrics of a pipeline run."""
    from nightmarenet.pipeline_runner import get_runner

    runner = get_runner(run_id)
    if runner is None:
        raise HTTPException(404, f"Pipeline run '{run_id}' not found")
    return PipelineStatusResponse(**runner.status())


@router.post(
    "/api/v1/pipeline/{run_id}/cancel",
    response_model=PipelineStatusResponse,
    responses={
        404: {"model": ErrorResponse},
        429: _RATE_LIMIT_RESPONSE,
        500: {"model": ErrorResponse},
    },
    summary="Cancel a running pipeline",
    tags=["pipeline"],
)
async def cancel_pipeline(run_id: str) -> PipelineStatusResponse:
    """Cancel a running pipeline, saving current checkpoint."""
    from nightmarenet.pipeline_runner import get_runner

    runner = get_runner(run_id)
    if runner is None:
        raise HTTPException(404, f"Pipeline run '{run_id}' not found")
    runner.cancel()
    return PipelineStatusResponse(**runner.status())


@router.get(
    "/api/v1/pipeline/{run_id}/report",
    response_model=PipelineReportResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        429: _RATE_LIMIT_RESPONSE,
        500: {"model": ErrorResponse},
    },
    summary="Get pipeline evaluation report",
    tags=["pipeline"],
)
async def get_pipeline_report(run_id: str) -> PipelineReportResponse:
    """Retrieve the evaluation report for a completed pipeline."""
    from nightmarenet.pipeline_runner import get_runner

    runner = get_runner(run_id)
    if runner is None:
        raise HTTPException(404, f"Pipeline run '{run_id}' not found")

    metrics = runner.pipeline.metrics
    if metrics.report_md is None:
        raise HTTPException(400, "Pipeline has not completed evaluation yet.")

    return PipelineReportResponse(
        run_id=run_id,
        report_md=metrics.report_md,
        comparison=metrics.comparison,
    )


@router.get(
    "/api/v1/pipeline/runs",
    response_model=PipelineRunsListResponse,
    responses={
        400: {"model": ErrorResponse},
        429: _RATE_LIMIT_RESPONSE,
        500: {"model": ErrorResponse},
    },
    summary="List all pipeline runs with pagination",
    tags=["pipeline"],
)
@limiter.limit("30/minute")
async def list_runs(
    request: Request,
    offset: int = Query(0, ge=0, description="Number of runs to skip"),
    limit: int = Query(50, ge=1, le=200, description="Maximum number of runs to return"),
) -> PipelineRunsListResponse:
    """List all pipeline runs with pagination support.

    Returns a paginated list of pipeline runs (including completed/historical
    runs from disk) with metadata for client-side pagination UI.
    Defaults to first 50 runs.
    """
    from nightmarenet.pipeline_runner import list_all_runs

    all_runs = list_all_runs(include_historical=True)
    total = len(all_runs)
    page = all_runs[offset : offset + limit]

    return PipelineRunsListResponse(
        runs=[PipelineStatusResponse(**run) for run in page],
        total=total,
        offset=offset,
        limit=limit,
    )


# ------------------------------------------------------------------
# WebSocket live progress stream
# ------------------------------------------------------------------


@router.websocket("/ws/runs/{run_id}")
async def websocket_pipeline_progress(websocket: WebSocket, run_id: str) -> None:
    """Stream live pipeline progress events over WebSocket."""
    from nightmarenet.pipeline_runner import get_runner

    await websocket.accept()

    runner = get_runner(run_id)
    if runner is None:
        await websocket.send_json({"error": f"Run '{run_id}' not found"})
        await websocket.close(code=4004)
        return

    try:
        while True:
            metrics = runner.status()
            await websocket.send_json(metrics)

            if not metrics.get("is_running", False):
                await websocket.send_json({"event": "complete", "run_id": run_id})
                break

            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        pass
    except Exception:
        try:
            await websocket.close(code=1011)
        except Exception:
            pass
