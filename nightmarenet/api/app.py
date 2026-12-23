"""Standalone FastAPI composition root.

Usage: ``uvicorn nightmarenet.api.app:app --host 0.0.0.0 --port 8000``.
"""

from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # API can still start without optional dotenv support.
    load_dotenv = None  # type: ignore[assignment,misc]

_env_path = Path(__file__).resolve().parents[2] / ".env"
if load_dotenv is not None:
    load_dotenv(_env_path)

from nightmarenet.api.badge import router as badge_router  # noqa: E402
from nightmarenet.api.bootstrap import _rate_limit_handler as _rate_limit_handler  # noqa: E402
from nightmarenet.api.bootstrap import (  # noqa: E402
    create_app,
    register_api_versioning,
    register_authentication,
    register_cors,
    register_rate_limiting,
    register_startup,
    register_telemetry,
)
from nightmarenet.api.constants import limiter  # noqa: E402
from nightmarenet.api.copilot import register_copilot_routes  # noqa: E402
from nightmarenet.api.data_optimize import register_data_optimize_routes  # noqa: E402
from nightmarenet.api.routes import _MAX_UPLOAD_BYTES as _MAX_UPLOAD_BYTES  # noqa: E402
from nightmarenet.api.routes import _apply_nightmare_distortions as _apply_nightmare_distortions  # noqa: E402
from nightmarenet.api.routes import (  # noqa: E402
    compliance_router,
    core_router,
    pipeline_router,
    runs_router,
)
from nightmarenet.api.suggest import register_suggest_routes  # noqa: E402
from nightmarenet.api.webhooks import router as webhooks_router  # noqa: E402

app = create_app()
register_startup(app)
register_telemetry(app)
register_rate_limiting(app)
register_authentication(app)
register_cors(app)
register_api_versioning(app)

# These modules accept the app explicitly to share the limiter without cycles.
register_copilot_routes(app, limiter)
register_suggest_routes(app, limiter)
register_data_optimize_routes(app, limiter)

# Preserve the standalone route registration order used by the hosted mount and schema.
app.include_router(badge_router)
app.include_router(core_router)
app.include_router(pipeline_router)
app.include_router(webhooks_router)
app.include_router(runs_router)
app.include_router(compliance_router)
