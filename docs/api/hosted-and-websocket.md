# Hosted HTTP and WebSocket contracts

This guide covers interfaces added by the hosted server. The committed [`openapi.json`](openapi.json) is generated from `nightmarenet.api.app:app` by [`scripts/export_openapi.py`](../../scripts/export_openapi.py); it describes the open-source core app and does not include the separate routers registered by [`nightmarenet_server.app.create_app`](../../nightmarenet_server/app.py). A hosted deployment serves its own interactive schema at `/docs` when FastAPI is installed. Use the links below for the hosted-only contracts.

The examples in this guide require a running hosted server and its configured database or identity provider where applicable. Core API endpoints mounted from `nightmarenet.api.app` are outside this hosted-only inventory.

## Hosted HTTP routes

| Route | Handler | Request and response |
|---|---|---|
| `GET /api/v1/server/health` | [`hosted_health`](../../nightmarenet_server/app.py) | No body. The handler returns `{"status":"ok","server_version":"…","core_version":"…","oauth_enabled":true,"sso_enabled":false}`. During graceful shutdown it returns HTTP 503 and `{"status":"shutting_down"}`. **Routing caveat:** `create_app` currently mounts the core app at `/` before registering this route, so Starlette's catch-all mount may receive the path first. |
| `GET /auth/{provider}/login` | [`oauth_login`](../../nightmarenet_server/auth/oauth.py) | `{provider}` is `github` or `google`. Redirects the browser to the configured provider; an unknown provider returns 404 and an unconfigured provider returns 503. |
| `GET /auth/{provider}/callback` | [`oauth_callback`](../../nightmarenet_server/auth/oauth.py) | Provider redirect with OAuth state/code handled by Authlib. On success returns `{"user":{…},"access_token":"…","refresh_token":"…","token_type":"bearer","expires_in":…}`. Exchange/profile errors return HTTP 400. |
| `POST /auth/refresh` | [`refresh_token_endpoint`](../../nightmarenet_server/auth/oauth.py) | JSON `{"refresh_token":"…"}`. Returns the token fields from `_issue_tokens`; missing token is 400 and invalid or non-refresh token is 401. |
| `GET /auth/me` | [`get_me`](../../nightmarenet_server/auth/oauth.py) | Requires `Authorization: Bearer <access-token>`. Returns user identity fields (`id`, `role`, `org_id`, and, when available, `email`, `name`, `avatar_url`). Missing/invalid credentials return 401. |
| `GET /api/v1/auth/sso/login?org_id=…` | [`sso_login`](../../nightmarenet_server/auth/oidc.py) | Browser redirect for the configured OIDC provider. `org_id` and/or `provider_id` select a provider. Stores state and PKCE verifier in the signed session and redirects to the identity provider. Missing provider is 503. |
| `GET /api/v1/auth/sso/callback?code=…&state=…` | [`sso_callback`](../../nightmarenet_server/auth/oidc.py) | Validates the session state, exchanges the code and validates the ID token. Returns `{"user":{…},"access_token":"…","refresh_token":"…","token_type":"bearer","expires_in":…}`. Missing/invalid state or code exchange returns 400; invalid ID token returns 401. |
| `GET /api/v1/orgs/{org_id}/sso-providers` | [`list_providers`](../../nightmarenet_server/auth/oidc.py) | Returns `{"items":[{…}],"total":N}`. Provider items omit `client_secret`. |
| `POST /api/v1/orgs/{org_id}/sso-providers` | [`create_provider`](../../nightmarenet_server/auth/oidc.py) | JSON requires `issuer` (or `metadata_url`) and `client_id`; optional fields include `name`, `client_secret`, `role_claim`, `role_mapping`, and `enabled`. Returns the created provider without `client_secret`; missing required fields return 400. |
| `DELETE /api/v1/orgs/{org_id}/sso-providers/{provider_id}` | [`delete_provider`](../../nightmarenet_server/auth/oidc.py) | Returns `{"id":"…","deleted":true}`; an unknown provider returns 404. |
| `POST /api/v1/keys` | [`mint_key`](../../nightmarenet_server/app.py) | JSON requires `org_id` and `user_id`; accepts optional `name` and `scopes`. Returns `{"id":"…","plaintext":"…","name":"…","scopes":[…]}`. The plaintext is shown only at creation. Missing IDs return 400. |
| `DELETE /api/v1/keys/{key_id}` | [`delete_key`](../../nightmarenet_server/app.py) | Requires a valid API key as a bearer credential. Returns `{"id":"…","revoked":true}`; an unknown key returns 404. |
| `POST /api/v1/search` | [`search`](../../nightmarenet_server/search/endpoints.py) | JSON `{"query":"completed runs","top_k":10,"filters":{}}`. `query` is 1–1000 characters; `top_k` is 1–50. Returns `{"results":[{"run_id":"…","relevance_score":0.87,"summary":"…","metadata":{}}],"filters":{…},"backend":"faiss"}`. Search failures return HTTP 500. |
| `GET /api/v1/audit` | [`list_audit_events`](../../nightmarenet_server/audit/endpoints.py) | Optional filters: `actor`, `entity`, `after`, `action`, `request_id`, `offset` (default 0), and `limit` (default 50, maximum 200). Returns `{"items":[{"id":"…","timestamp":"…","actor_id":"…","actor_role":"…","action":"…","entity_type":"…","entity_id":"…","metadata":{},"ip_address":"…","request_id":"…","org_id":"…"}],"total":N,"offset":0,"limit":50}`. Query errors return 500. |

These paths are registered by the hosted application and are not included by the core OpenAPI exporter. Router-specific availability depends on optional hosted dependencies and configuration; for example, OAuth provider routes require a configured provider. The health-route ordering caveat above is called out because it affects whether requests reach that handler in the current application.

## Hosted run-event WebSocket

The hosted route is registered by [`build_realtime_router`](../../nightmarenet_server/realtime/websocket.py) and mounted by [`_attach_realtime`](../../nightmarenet_server/app.py):

```text
ws://<host>/ws/runs/<run_id>
wss://<host>/ws/runs/<run_id>  # TLS deployments
```

This subscription is for a hosted training run. It is distinct from the core app's `/ws/runs/{run_id}` route, which reports in-process pipeline-runner status. The hosted router is attached before the core app mount, so hosted deployments route this path to the hosted broker. The hosted socket currently accepts the connection without a WebSocket token check; deployments should put access control at the network/proxy boundary if required.

On connection the server accepts the socket and immediately sends this acknowledgement:

```json
{"type":"subscribed","run_id":"run-123"}
```

Then it forwards events published by `nightmarenet_server.tasks.training.execute_pipeline` for that run. Pipeline progress events contain the metrics snapshot plus `run_id` and an ISO-8601 `ts`; the snapshot fields are `status`, `current_cycle`, `total_cycles`, `current_phase`, `phase_loss`, `progress_pct`, `eta_seconds`, `history`, `per_cycle_metrics`, `error`, and `has_report`. For example:

```json
{
  "run_id":"run-123",
  "ts":"2026-01-15T10:20:30+00:00",
  "status":"training",
  "current_cycle":1,
  "total_cycles":3,
  "current_phase":"wake",
  "phase_loss":0.42,
  "progress_pct":38.5,
  "eta_seconds":120.0,
  "history":[],
  "per_cycle_metrics":[],
  "error":null,
  "has_report":false
}
```

The task also publishes terminal messages. On success, `metrics` is the
serialized result of `pipeline.metrics.to_dict()`; it is not a separate
`metrics.accuracy` object. For example, the completed event has this shape:

```json
{
  "type": "completed",
  "run_id": "run-123",
  "metrics": {
    "status": "evaluating",
    "current_cycle": 1,
    "total_cycles": 1,
    "current_phase": "evaluate",
    "phase_loss": 0.42,
    "progress_pct": 88.0,
    "eta_seconds": 0.0,
    "history": [],
    "per_cycle_metrics": [],
    "error": null,
    "has_report": true
  }
}
```

```json
{"type":"error","run_id":"run-123","error":"Pipeline error"}
```

The server forwards either terminal message and then ends the subscription loop and closes the socket. A server shutdown also ends the stream (shutdown code 1001); it does not send the internal `__shutdown__` marker as an application message. A client disconnect is caught, logged, and unsubscribed in the handler's `finally` block. Subscriptions are in-memory and per process; they do not replay earlier events, so connect while the run is active. If a connection drops, reconnecting subscribes to future messages only. The frontend's [`buildRunWsUrl`](../../frontend/src/lib/websocket.ts) and [`useWebSocket`](../../frontend/src/hooks/useWebSocket.ts) reconnect with backoff. `useWebSocket` invokes its optional `onReconnect` callback after reconnecting, but does not fetch or refresh run state itself; the caller must provide a callback that performs any needed refresh.

Minimal browser client:

```js
const socket = new WebSocket("wss://host.example/ws/runs/run-123");
socket.addEventListener("message", ({ data }) => {
  const event = JSON.parse(data);
  if (event.type === "subscribed") console.log("Listening to", event.run_id);
  if (event.type === "completed" || event.type === "error") socket.close();
  // Progress snapshots have status/progress_pct/current_phase fields.
});
```

The broker queue holds up to 1024 pending messages per subscriber and drops the oldest queued event when full. This live stream is best-effort rather than a durable event log; use the hosted run/status API to recover current state after reconnecting.
