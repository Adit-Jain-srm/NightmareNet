# Resume a persisted pipeline run

Create a pipeline with `save_every_phase: true` to save checkpoints at phase
boundaries. The API defaults to `false`, so enable it when creating a run that
may need to be resumed. Checkpoint and run directories must survive a restart.

After a restart, an interrupted run can be resumed with
`POST /api/v1/pipeline/{run_id}/resume`. The service selects the latest completed
phase checkpoint and continues with the next phase. The original run remains
interrupted. The resumed execution receives a new run ID and records
`parent_run_id` and `resume_from` in its status and persisted record.

```sh
curl -X POST http://localhost:8000/api/v1/pipeline/ORIGINAL_RUN_ID/resume
```

Older records may lack ingestion inputs or have checkpoints outside the run
directory. Supply the original inputs and, if necessary, the checkpoint path:

```json
{
  "checkpoint_path": "checkpoints/ORIGINAL_RUN_ID/cycle-0-dream",
  "ingest_kwargs": {"text_content": "Original training text"}
}
```

Use the same source as the original run. Files, URLs or datasets must remain
available to the resumed process. Checkpoints are validated against the saved
configuration before starting. Missing, incomplete or incompatible checkpoints
are rejected and the original record and artifacts are left unchanged. A
checkpoint from an interrupted partial phase is not used as a completed phase.
