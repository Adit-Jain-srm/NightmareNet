# Local Stack Development

NightmareNet's local stack covers the FastAPI backend and Next.js frontend.
Prefer the unified developer CLI for day-to-day work; Docker Compose remains
available for the full hosted profile.

## Preferred workflow (`nightmarenet dev`)

Install once:

```bash
pip install -e ".[dev,api]"
```

| Task | Command |
|------|---------|
| Help | `nightmarenet dev --help` |
| Lint (ruff + mypy + ESLint) | `nightmarenet dev lint` |
| Python-only lint (CI core) | `nightmarenet dev lint --python-only` |
| Tests (pytest, `not slow`) | `nightmarenet dev test` |
| Frontend tests | `nightmarenet dev test --frontend` |
| Format | `nightmarenet dev format` |
| Migrations | `nightmarenet dev migrate` |
| API + frontend hot reload | `nightmarenet dev serve` |
| Docker Compose + health | `nightmarenet dev docker` |
| Benchmark script | `nightmarenet dev benchmark` |
| Lint + test (like `make check`) | `nightmarenet dev check` |

These commands use Python `subprocess` (no bash), so they work on Windows PowerShell,
macOS, and Linux. Makefile targets (`make check`, `make test`, …) still work.

## Architecture

### Compose profiles and traffic

The default Compose configuration starts the API and frontend. Enabling the
`hosted` profile adds PostgreSQL, Redis, Jaeger, and the worker. All services use
the `nightmarenet` bridge network. Solid arrows below show request or configured
service traffic; dotted arrows show Compose health-gated startup dependencies.
The profile and mounts are defined in [`docker-compose.yml`](../../docker-compose.yml);
the frontend proxy paths come from [`next.config.ts`](../../frontend/next.config.ts).

```mermaid
flowchart LR
  browser[Browser] -->|HTTP :3000| frontend[frontend\nNext.js]
  frontend -->|/api/* and /ws/* proxy\nNEXT_API_REWRITE_URL| api[api\nFastAPI :8000]
  frontend -.->|waits for healthy| api

  subgraph hosted["hosted profile services"]
    worker[worker\nCelery]
    db[(db\nPostgreSQL :5432)]
    redis[(redis\nRedis :6379)]
    jaeger[jaeger\nUI :16686 · OTLP :4317/:4318]
    worker -.->|waits for healthy| db
    worker -.->|waits for healthy| redis
    worker -->|NIGHTMARENET_DATABASE_URL| db
    worker -->|NIGHTMARENET_REDIS_URL| redis
  end

  classDef defaultService fill:#e8f1ff,stroke:#4776a8,color:#172b4d
  classDef hostedService fill:#fff1d6,stroke:#b7791f,color:#4a3210
  class frontend,api defaultService
  class worker,db,redis,jaeger hostedService
```

**Legend:** Solid arrows are configured traffic or requests; dotted arrows are
`depends_on` health conditions. Blue nodes start in the default profile; amber
nodes require `--profile hosted`. The worker's database and Redis URLs configure
its hosted connections. Compose also sets `RATE_LIMIT_REDIS_URL` on the OSS API,
but the standalone API does not consume that hosted-platform setting.

The frontend waits for the API health check. The worker waits for healthy
PostgreSQL and Redis containers before starting. Jaeger is included in the
hosted profile but has no `depends_on` relationship in this Compose file.

### Volumes and mounts

| Mount | Services | Type and purpose |
|-------|----------|------------------|
| `./configs:/app/configs:ro` | `api`, `worker` | Read-only bind mount of repository configs |
| `api_data:/app/data` | `api`, `worker` | Shared named volume for application data |
| `api_checkpoints:/app/checkpoints` | `api`, `worker` | Shared named volume for checkpoints |
| `./frontend:/app` | `frontend` | Bind mount of the frontend source for development |
| `frontend_node_modules:/app/node_modules` | `frontend` | Named volume for installed Node dependencies |
| `db_data:/var/lib/postgresql/data` | `db` | PostgreSQL persistent data |
| `redis_data:/data` | `redis` | Redis persistence data |

Named volumes are managed by Docker and persist independently of container
lifetimes. `api_data` and `api_checkpoints` are the volumes shared between the
API and worker. The Compose file also defines one `nightmarenet` bridge network
for all services.

## Configuration

Copy `.env.example` to `.env` at the repo root. Frontend rewrites in
`frontend/next.config.ts` proxy `/api/v1/*` to the backend.

Optional production error reporting: set `NEXT_PUBLIC_SENTRY_DSN` to a
Sentry-compatible DSN (see `.env.example`). When unset, the frontend skips
remote reporting and logs errors locally during development.

## Docker Compose

```bash
# Full stack with health verification
nightmarenet dev docker

# Or classic compose
docker compose up

# Hosted profile (worker + db + redis + Jaeger)
docker compose --profile hosted up
# equivalent:
nightmarenet dev docker --profile hosted
```

## Verifying the Stack

Once the stack is up, confirm everything is actually healthy instead of guessing from log output:

```bash
make verify-stack
```

This runs `scripts/verify_docker_compose.py`, which sequentially checks the API's
`/api/v1/health` endpoint and prints a PASS/FAIL/SKIP summary with per-check timing.
It exits non-zero if any required check fails, so it's safe to use in CI.

If you started the stack with the `hosted` profile, also verify Redis, Postgres, the
worker, and API-to-service network reachability by passing `--profile hosted`:

```bash
make verify-stack VERIFY_STACK_ARGS="--profile hosted"
```

Under the default profile, a down `redis`/`db`/`worker` is reported as `SKIP` (not a
failure) since those services aren't part of the default stack — see the note above.
