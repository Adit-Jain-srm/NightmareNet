# Architecture Overview

This document maps the NightmareNet codebase for new contributors: how the modules depend on each other, how the training pipeline flows, and where the OSS core ends and the hosted server begins.

## Module relationships

The OSS core (`nightmarenet/`) is self-contained. The hosted server (`nightmarenet_server/`) and the Next.js `frontend/` build on top of it, but the core never imports from them.

```mermaid
graph TD
    CLI["nightmarenet.cli"]
    Pipeline["nightmarenet.pipeline.Pipeline"]
    Phases["nightmarenet.phases<br/>(ingest, optimize, prepare, train, evaluate, export)"]
    Training["nightmarenet.training<br/>(trainer, Wake/Dream/Nightmare/Compress)"]
    Distortions["nightmarenet.distortions<br/>(registry, base, engines)"]
    Compression["nightmarenet.compression"]
    Evaluation["nightmarenet.evaluation<br/>(Evaluator, metrics)"]
    API["nightmarenet.api.app<br/>(FastAPI)"]

    Server["nightmarenet_server<br/>(auth, DB, workers, search)"]
    Frontend["frontend<br/>(Next.js dashboard)"]

    CLI --> Pipeline
    CLI --> Distortions
    CLI --> Evaluation
    Pipeline --> Phases
    Phases --> Training
    Phases --> Evaluation
    Training --> Distortions
    Training --> Compression
    Evaluation --> Distortions
    API --> Pipeline
    API --> Distortions
    API --> Evaluation

    Server --> API
    Frontend --> API
    Frontend --> Server

    classDef core fill:#06B6D4,stroke:#0891B2,color:#020617
    classDef hosted fill:#818CF8,stroke:#6366F1,color:#020617
    class CLI,Pipeline,Phases,Training,Distortions,Compression,Evaluation,API core
    class Server,Frontend hosted
```

> [!IMPORTANT]
> The OSS core (`nightmarenet/`) must **not** import from `nightmarenet_server/`, and must not depend on PostgreSQL, Redis, Celery, or OAuth libraries. See the OSS/hosted boundary table in [`CONTRIBUTING.md`](../../CONTRIBUTING.md#architecture-pointers).

## Pipeline phase flow

`Pipeline.run()` (in [`nightmarenet/pipeline.py`](../../nightmarenet/pipeline.py)) executes a fixed sequence of orchestration phases, each implemented as a `Phase` subclass. `EvaluatePhase` internally invokes `ExportPhase`.

```mermaid
flowchart LR
    Ingest["IngestPhase<br/>load dataset"]
    Optimize["OptimizePhase<br/>adaption / data prep"]
    Prepare["PreparePhase<br/>dataloaders, trainer, distortion_fn"]
    Train["TrainPhase<br/>Wake -> Dream -> Nightmare -> Compress"]
    Evaluate["EvaluatePhase<br/>metrics + comparison"]
    Export["ExportPhase<br/>artifacts + report"]

    Ingest --> Optimize --> Prepare --> Train --> Evaluate --> Export
```

Each orchestration phase implements the abstract base in [`nightmarenet/phases/base.py`](../../nightmarenet/phases/base.py):

```python
class Phase(abc.ABC):
    name: str = "phase"

    @abc.abstractmethod
    def execute(self, context: PipelineContext) -> PhaseResult:
        ...
```

- **`PipelineContext`** is a dataclass holding all mutable run state (`run_id`, `config`, `dataset`, `train_dl`, `trainer`, `history`, `trained_results`, `comparison`, `report_md`, …). Each phase reads and mutates it in place.
- **`PhaseResult`** reports `success`, `phase_name`, an optional `error`, and a `data` dict.

The four *training* sub-phases (Wake → Dream → Nightmare → Compress) run **inside** `TrainPhase`; their implementations live in `nightmarenet/training/` (trainer and phase logic), not in `nightmarenet/phases/`.

## Evaluation flow

`EvaluatePhase` uses the `Evaluator` (in [`nightmarenet/evaluation/evaluator/core.py`](../../nightmarenet/evaluation/evaluator/core.py)), which dispatches string metric names to functions in [`nightmarenet/evaluation/metrics.py`](../../nightmarenet/evaluation/metrics.py):

```mermaid
flowchart TD
    Config["config.evaluation.metrics<br/>(list of names)"]
    Evaluator["Evaluator.evaluate()"]
    Recall["recall_score"]
    Gen["generalization_score"]
    Rob["robustness_score"]
    Hall["hallucination_rate"]
    Cls["classification_metrics"]

    Config --> Evaluator
    Evaluator --> Recall
    Evaluator --> Gen
    Evaluator --> Rob
    Evaluator --> Hall
    Evaluator --> Cls
```

See [Adding Metrics](adding-metrics.md) for how to extend this dispatch.

## Key entry points

| Entry point | Location | Role |
|---|---|---|
| `Pipeline` | `nightmarenet.pipeline` | Orchestrates the 4-phase cycle. |
| `main` | `nightmarenet.cli` | The `nightmarenet` console command. |
| `get_registry` | `nightmarenet.distortions.registry` | Lazy-singleton distortion registry. |
| `Evaluator` | `nightmarenet.evaluation.evaluator` | Multi-strength robustness scoring. |
| `app` | `nightmarenet.api.app` | FastAPI app for the OSS HTTP surface. |

## Server architecture

### Standalone and hosted request paths

The browser-facing frontend is the same Next.js application in either setup. Its `/api/*` rewrite points to the API process selected by `NEXT_API_REWRITE_URL`. A standalone deployment targets the OSS FastAPI app; a hosted deployment targets the hosted FastAPI wrapper, which adds hosted routes and mounts the OSS app at `/`.

```mermaid
flowchart TD
    Browser["Browser"]
    Web["Next.js frontend<br/>frontend/"]
    Rewrite{"API rewrite target<br/>NEXT_API_REWRITE_URL"}
    OSS["Standalone FastAPI<br/>nightmarenet.api.app"]
    Hosted["Hosted FastAPI wrapper<br/>nightmarenet_server.app"]
    HostedRoutes["Hosted routes<br/>auth, keys, audit, realtime"]
    MountedCore["Mounted OSS FastAPI app<br/>nightmarenet.api.app"]
    Runner["PipelineRunner<br/>background thread"]
    Pipeline["nightmarenet Pipeline"]
    DB[("Hosted database<br/>SQLite default; PostgreSQL optional")]
    Redis[("Redis<br/>optional: cache, rate-limit backend, or Celery broker")]
    Search["Optional hosted search route<br/>local FAISS / NumPy index"]
    Worker["Hosted worker<br/>optional fallback poller or Celery task"]

    Browser -->|"page request"| Web
    Web -->|"/api/* rewrite"| Rewrite
    Rewrite -->|"standalone target"| OSS
    Rewrite -->|"hosted target"| Hosted
    OSS -->|"pipeline create request"| Runner
    Runner --> Pipeline
    Hosted -->|"hosted endpoint"| HostedRoutes
    Hosted -->|"other API routes"| MountedCore
    MountedCore -->|"pipeline create request"| Runner
    HostedRoutes -->|"DB-backed routes"| DB
    HostedRoutes -.->|"optional search route"| Search
    Hosted -.->|"optional rate-limit backend"| Redis
    Worker -.->|"reads pending runs / broker"| DB
    Worker -.->|"Celery broker when configured"| Redis

    classDef core fill:#06B6D4,stroke:#0891B2,color:#020617
    classDef hosted fill:#818CF8,stroke:#6366F1,color:#020617
    classDef optional fill:#F8FAFC,stroke:#64748B,color:#0F172A,stroke-dasharray:5 5
    class OSS,Runner,Pipeline,MountedCore core
    class Hosted,HostedRoutes hosted
    class DB,Redis,Search,Worker optional
```

**Legend:** solid arrows show the request or execution path; dashed arrows show optional hosted integrations. `NEXT_API_REWRITE_URL` selects which API process receives the frontend request. In the hosted process, `create_app()` registers hosted routers before mounting the OSS app, so hosted endpoints are served by the wrapper and remaining OSS endpoints by the mounted core.

For a standalone pipeline request, `POST /api/v1/pipeline/create` reaches the OSS app and starts a `PipelineRunner` thread, which runs the core `Pipeline`. For a hosted request to a hosted route, the wrapper handles the route and uses the hosted database where that route needs persistence. The hosted worker is a separate optional execution path: the fallback worker polls pending database runs, while Celery exposes a task entry point using Redis as its broker. The current OSS pipeline-create route does not enqueue that hosted task.

For example, a standalone `POST /api/v1/pipeline/create` follows `Browser → Next.js → rewrite → OSS FastAPI → PipelineRunner → Pipeline`. A hosted `POST /api/v1/search` follows `Browser → Next.js → rewrite → hosted FastAPI → hosted search route → local search index`; database, Redis, and worker components are only involved where the selected hosted route or deployment config uses them.

| Diagram element | Implementation |
|---|---|
| Frontend API rewrites | [`frontend/next.config.ts`](../../frontend/next.config.ts) |
| Standalone API and pipeline-create route | [`nightmarenet/api/app.py`](../../nightmarenet/api/app.py), [`nightmarenet/pipeline_runner.py`](../../nightmarenet/pipeline_runner.py) |
| Hosted wrapper, router registration, and core mount | [`nightmarenet_server/app.py`](../../nightmarenet_server/app.py) |
| Hosted database configuration | [`nightmarenet_server/models/base.py`](../../nightmarenet_server/models/base.py) |
| Optional Redis rate-limit backend | [`nightmarenet_server/middleware/rate_limiting.py`](../../nightmarenet_server/middleware/rate_limiting.py) |
| Hosted search router and local index | [`nightmarenet_server/search/endpoints.py`](../../nightmarenet_server/search/endpoints.py), [`nightmarenet_server/search/index.py`](../../nightmarenet_server/search/index.py) |
| Hosted task and worker paths | [`nightmarenet_server/tasks/celery_app.py`](../../nightmarenet_server/tasks/celery_app.py), [`nightmarenet_server/tasks/training.py`](../../nightmarenet_server/tasks/training.py), [`nightmarenet_server/tasks/fallback_worker.py`](../../nightmarenet_server/tasks/fallback_worker.py) |

See [`docs/development/local-stack.md`](local-stack.md) for local startup instructions. Compose service profiles and environment settings are in [`docker-compose.yml`](../../docker-compose.yml).

## Related Documentation

- [Adding Distortions](adding-distortions.md) — extend the distortion registry.
- [Adding Metrics](adding-metrics.md) — extend the evaluator.
- [Local Stack](local-stack.md) — run the API + frontend locally.
- [`CONTRIBUTING.md`](../../CONTRIBUTING.md) — the OSS/hosted boundary and entry points.
