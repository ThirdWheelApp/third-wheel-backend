"""
Main FastAPI Application

Initializes the Third Wheel backend with all routes,
middleware, and configuration.

Key Features:
- CamelCase response serialization for frontend compatibility
- CORS configuration for development and production
- Automatic database table creation
- LLM service integration
"""

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.routing import APIRoute
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import asyncio
import importlib
import json
import logging
import os
import re
import time

from app.config.settings import settings
from app.db.database import engine, Base
from app.llm import client as llm_client
from app.api.routes import users, sessions, checkins, websocket, groups, notifications, tasks
from app.api.routes import auth as auth_routes
from app.api.routes import context_graph as context_graph_routes
from app.utils.logger import get_logger
from app.utils.serializers import convert_keys_to_camel

logger = get_logger(__name__)


class _RedactTokenFilter(logging.Filter):
    """Uvicorn logs WebSocket paths with their query string; never log tokens."""

    _pattern = re.compile(r"((?:access_)?token=)[^&\s\"']+", re.IGNORECASE)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if isinstance(record.msg, str):
                record.msg = self._pattern.sub(r"\1[redacted]", record.msg)
            if isinstance(record.args, tuple):
                record.args = tuple(
                    self._pattern.sub(r"\1[redacted]", arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
        except Exception:  # noqa: BLE001
            pass
        return True


for _logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
    logging.getLogger(_logger_name).addFilter(_RedactTokenFilter())

schema_startup_status = {
    "status": "not_started",
    "started_at": None,
    "completed_at": None,
    "error": None,
}


class WebSocketLoggingMiddleware:
    """
    Pure ASGI middleware to log WebSocket connection attempts.

    BaseHTTPMiddleware only handles HTTP scopes, so WebSocket connections
    are invisible to it. This middleware logs ALL scope types including websocket.
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] == "websocket":
            # Path only: the query string can carry an auth token.
            logger.info(f">>> WEBSOCKET CONNECT: {scope.get('path', 'unknown')}")

        await self.app(scope, receive, send)


class BasePathMiddleware:
    """
    Serve every route under BASE_PATH as well: a shared tunnel forwards
    https://host/thirdwheel/api/... unchanged. The path is kept and root_path
    set, so routing strips the prefix and redirects keep it. Requests without
    the prefix still work (local health checks).
    """

    def __init__(self, app: ASGIApp, base_path: str = ""):
        self.app = app
        self.base = (base_path or "").rstrip("/")

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if self.base and scope["type"] in ("http", "websocket"):
            path = scope.get("path", "")
            if path == self.base and scope["type"] == "http":
                query = scope.get("query_string", b"").decode("latin-1")
                target = self.base + "/" + (f"?{query}" if query else "")
                await RedirectResponse(target, status_code=308)(scope, receive, send)
                return
            if path.startswith(self.base + "/"):
                scope = dict(scope, root_path=self.base)
        await self.app(scope, receive, send)


class WebApp(StaticFiles):
    """
    The built web app. A path that isn't a file gets the app's page (its own
    screens), except API and WebSocket paths, which keep their 404.
    """

    async def get_response(self, path: str, scope: Scope):
        try:
            response = await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            # Only client-side routes fall back. A missing asset must stay a 404.
            if exc.status_code != 404 or path.split("/", 1)[0] in {"api", "ws"} or "." in path.rsplit("/", 1)[-1]:
                raise
            path = "index.html"
            response = await super().get_response(path, scope)

        if path.endswith(".webmanifest"):
            response.headers["Content-Type"] = "application/manifest+json"
        if path in {".", "", "index.html", "sw.js"}:
            response.headers["Cache-Control"] = "no-cache"
        elif re.fullmatch(r"_expo/static/.+-[a-f0-9]{8,}\.[^/]+", path):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


class CamelCaseMiddleware(BaseHTTPMiddleware):
    """
    Middleware to convert JSON response keys from snake_case to camelCase.

    This ensures frontend compatibility without changing internal Python conventions.
    Only applies to JSON responses, not WebSocket or other content types.
    """

    async def dispatch(self, request: Request, call_next):
        # Skip WebSocket connections - middleware interferes with upgrade
        if request.headers.get("upgrade", "").lower() == "websocket":
            return await call_next(request)

        response = await call_next(request)

        # Only process JSON responses
        content_type = response.headers.get("content-type", "")
        if "application/json" not in content_type:
            return response

        # Read and transform response body
        body = b""
        async for chunk in response.body_iterator:
            body += chunk

        if body:
            try:
                # Parse JSON, convert keys, and re-serialize
                data = json.loads(body)
                camel_data = convert_keys_to_camel(data)
                new_body = json.dumps(camel_data)

                # Copy headers but exclude Content-Length (will be recalculated)
                new_headers = {
                    k: v for k, v in response.headers.items()
                    if k.lower() != 'content-length'
                }

                # Create new response with transformed body
                return Response(
                    content=new_body,
                    status_code=response.status_code,
                    headers=new_headers,
                    media_type="application/json"
                )
            except json.JSONDecodeError:
                # If not valid JSON, return original
                return Response(
                    content=body,
                    status_code=response.status_code,
                    headers=dict(response.headers),
                    media_type=content_type
                )

        return response


def run_schema_migrations():
    """
    Run any pending schema migrations.

    This handles alterations that create_all() doesn't cover.
    Each migration is idempotent (safe to run multiple times).
    """
    from sqlalchemy import text

    with engine.connect() as conn:
        # Migration: Make sessions.group_id nullable for private sessions
        # Private sessions can exist without a group (solo user, no partner yet)
        try:
            conn.execute(text("""
                ALTER TABLE sessions ALTER COLUMN group_id DROP NOT NULL
            """))
            conn.commit()
            logger.info("Migration: sessions.group_id is now nullable")
        except Exception as e:
            # Column might already be nullable - that's fine
            if "cannot alter" not in str(e).lower() and "already" not in str(e).lower():
                logger.warning(f"Migration warning (group_id): {e}")
            conn.rollback()

        # Migration: Ensure user foreign keys cascade on update
        try:
            conn.execute(text("""
                ALTER TABLE sessions DROP CONSTRAINT IF EXISTS sessions_created_by_fkey;
                ALTER TABLE sessions
                    ADD CONSTRAINT sessions_created_by_fkey
                    FOREIGN KEY (created_by) REFERENCES users(id) ON UPDATE CASCADE;
            """))
            conn.execute(text("""
                ALTER TABLE groups DROP CONSTRAINT IF EXISTS groups_partner1_id_fkey;
                ALTER TABLE groups
                    ADD CONSTRAINT groups_partner1_id_fkey
                    FOREIGN KEY (partner1_id) REFERENCES users(id) ON DELETE CASCADE ON UPDATE CASCADE;
            """))
            conn.execute(text("""
                ALTER TABLE groups DROP CONSTRAINT IF EXISTS groups_partner2_id_fkey;
                ALTER TABLE groups
                    ADD CONSTRAINT groups_partner2_id_fkey
                    FOREIGN KEY (partner2_id) REFERENCES users(id) ON DELETE CASCADE ON UPDATE CASCADE;
            """))
            conn.execute(text("""
                ALTER TABLE private_user_context DROP CONSTRAINT IF EXISTS private_user_context_user_id_fkey;
                ALTER TABLE private_user_context
                    ADD CONSTRAINT private_user_context_user_id_fkey
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE ON UPDATE CASCADE;
            """))
            conn.execute(text("""
                ALTER TABLE check_ins DROP CONSTRAINT IF EXISTS check_ins_assigned_to_fkey;
                ALTER TABLE check_ins
                    ADD CONSTRAINT check_ins_assigned_to_fkey
                    FOREIGN KEY (assigned_to) REFERENCES users(id) ON DELETE CASCADE ON UPDATE CASCADE;
            """))
            conn.execute(text("""
                ALTER TABLE check_ins DROP CONSTRAINT IF EXISTS check_ins_verifier_id_fkey;
                ALTER TABLE check_ins
                    ADD CONSTRAINT check_ins_verifier_id_fkey
                    FOREIGN KEY (verifier_id) REFERENCES users(id) ON DELETE SET NULL ON UPDATE CASCADE;
            """))
            conn.execute(text("""
                ALTER TABLE notifications DROP CONSTRAINT IF EXISTS notifications_user_id_fkey;
                ALTER TABLE notifications
                    ADD CONSTRAINT notifications_user_id_fkey
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE ON UPDATE CASCADE;
            """))
            conn.commit()
            logger.info("Migration: user foreign keys now cascade on update")
        except Exception as e:
            logger.warning(f"Migration warning (user FK cascades): {e}")
            conn.rollback()

        # Migration: password sign-in (accounts no longer live in Supabase).
        try:
            conn.execute(text("ALTER TABLE users ADD COLUMN IF NOT EXISTS password_hash VARCHAR(255)"))
            conn.commit()
            logger.info("Migration: users.password_hash ready")
        except Exception as e:
            conn.rollback()
            logger.warning(f"Migration users.password_hash skipped: {e}")

        # Migration: Support pending relationship invites before partner signup.
        try:
            conn.execute(text("""
                ALTER TABLE groups ALTER COLUMN partner2_id DROP NOT NULL
            """))
            conn.execute(text("""
                ALTER TABLE groups ADD COLUMN IF NOT EXISTS partner2_email VARCHAR(255)
            """))
            conn.execute(text("""
                ALTER TABLE groups ADD COLUMN IF NOT EXISTS invite_token VARCHAR(64)
            """))
            conn.execute(text("""
                ALTER TABLE groups ADD COLUMN IF NOT EXISTS relationship_type VARCHAR(100)
            """))
            conn.execute(text("""
                ALTER TABLE groups ADD COLUMN IF NOT EXISTS relationship_description TEXT
            """))
            conn.execute(text("""
                ALTER TABLE groups ADD COLUMN IF NOT EXISTS is_long_distance BOOLEAN
            """))
            conn.execute(text("""
                CREATE INDEX IF NOT EXISTS idx_groups_partner2_email ON groups(partner2_email)
            """))
            conn.execute(text("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_groups_invite_token_unique
                ON groups(invite_token)
                WHERE invite_token IS NOT NULL
            """))
            conn.commit()
            logger.info("Migration: pending relationship invite columns ready")
        except Exception as e:
            logger.warning(f"Migration warning (pending invites): {e}")
            conn.rollback()


def initialize_database_schema():
    """
    Initialize database tables and run idempotent schema migrations.

    This intentionally runs outside the FastAPI lifespan critical path so
    Railway can complete health checks even if the database is slow to accept
    connections during deploy.
    """
    schema_startup_status.update({
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "completed_at": None,
        "error": None,
    })

    try:
        # Ensure all model classes are registered on Base.metadata.
        from app.db import models  # noqa: F401

        logger.info("Creating database tables...")
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created successfully")

        logger.info("Running schema migrations...")
        run_schema_migrations()
        logger.info("Schema migrations complete")

        schema_startup_status.update({
            "status": "ready",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "error": None,
        })
    except Exception as exc:
        logger.exception("Database schema initialization failed")
        schema_startup_status.update({
            "status": "failed",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "error": str(exc),
        })


# Modules that conversation code imports inside functions (mostly to avoid import cycles). Read from the
# external drive on first use, they held up the first conversation after a restart by about 11 seconds, so
# they are imported once in the background as soon as the database is ready. tests/test_startup.py checks
# that the list covers every such import.
WARM_UP_MODULES = (
    "app.context_graph.consolidate",
    "app.context_graph.forget",
    "app.context_graph.service",
    "app.context_graph.store",
    "app.db.database",
    "app.db.models",
    "app.llm",
    "app.llm.mock",
    "app.llm.openai_compat",
    "app.services.checkin_service",
    "app.services.mail",
    "app.services.session_service",
    "app.therapy.engine",
    "app.therapy.gate",
    "app.therapy.lifecycle",
    "app.therapy.memory",
    "app.therapy.prompts",
    "app.therapy.runtime",
    "app.therapy.safety",
    "app.therapy.summaries",
    "app.utils.auth",
)


def warm_up_imports() -> None:
    """Import WARM_UP_MODULES (in a thread: never on the event loop)."""
    started = time.monotonic()
    for name in WARM_UP_MODULES:
        try:
            importlib.import_module(name)
        except Exception:  # noqa: BLE001 - the conversation imports it again and reports a real failure
            logger.warning("warm_up_import_failed module=%s", name, exc_info=True)
    logger.info("warm_up_imports_done seconds=%.1f", time.monotonic() - started)


async def run_after_schema_ready(schema_task: asyncio.Task) -> None:
    """
    Background work that needs the tables: it waits for schema creation to finish. On a new database
    that can take minutes, and the sweeper's first query used to fail with 'relation "sessions" does
    not exist'.
    """
    await asyncio.shield(schema_task)  # shielded: cancelling this at shutdown leaves the schema task alone
    if schema_startup_status["status"] != "ready":
        logger.warning("Background work not started: database schema initialization did not finish")
        return
    await asyncio.to_thread(warm_up_imports)
    from app.services.mail import run_mail_loop

    jobs = [run_mail_loop()]  # returns at once when email is off
    if settings.SESSION_SWEEPER_ENABLED:
        from app.therapy.lifecycle import run_sweeper

        jobs.append(run_sweeper())
    await asyncio.gather(*jobs)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifecycle handler.

    Runs on startup and shutdown.
    """
    logger.info("Starting Third Wheel Backend...")
    logger.info(f"Environment: {settings.ENVIRONMENT}")
    logger.info(f"LLM Model: {settings.LLM_MODEL}")

    schema_task = asyncio.create_task(asyncio.to_thread(initialize_database_schema))
    try:
        await asyncio.wait_for(
            asyncio.shield(schema_task),
            timeout=settings.STARTUP_DB_INIT_WAIT_SECONDS,
        )
    except asyncio.TimeoutError:
        logger.warning(
            "Database schema initialization is still running after "
            f"{settings.STARTUP_DB_INIT_WAIT_SECONDS}s; continuing startup"
        )

    background_task = asyncio.create_task(run_after_schema_ready(schema_task))

    try:
        yield
    finally:
        background_task.cancel()
        if not schema_task.done():
            logger.warning("Database schema initialization still running during shutdown")

        # Shutdown: Cleanup
        logger.info("Shutting down Third Wheel Backend...")


# Initialize FastAPI app
_is_production = settings.ENVIRONMENT == "production"

app = FastAPI(
    title="Third Wheel API",
    description="Backend API for Third Wheel couples therapy platform",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None if _is_production else "/docs",
    redoc_url=None if _is_production else "/redoc",
    openapi_url=None if _is_production else "/openapi.json",
)

# Configure CORS
if settings.ENVIRONMENT == "development":
    # Development: Allow local origins
    allowed_origins = [
        "http://localhost:8081",  # Expo dev server
        "http://localhost:8082",  # Expo dev server (alternate port)
        "http://localhost:19006",  # Expo web
        "http://localhost:3000",   # React dev server
        "exp://localhost:8081",   # Expo Go
    ]
    logger.info(f"CORS enabled for development origins: {allowed_origins}")
else:
    # Production: Use configured origins
    configured_origins = [origin.strip() for origin in settings.ALLOWED_ORIGINS.split(",") if origin.strip()]
    localhost_origins = [
        "http://localhost:8081",
        "http://localhost:8082",
        "http://localhost:19006",
        "http://localhost:3000",
    ]

    if settings.ALLOW_LOCALHOST_ORIGINS:
        allowed_origins = list(dict.fromkeys(configured_origins + localhost_origins))
    else:
        allowed_origins = configured_origins

    logger.info(f"CORS enabled for production origins: {allowed_origins}")

# With allow_credentials=True, wildcard '*' should be expressed via regex
# so browsers receive the requesting Origin value (not '*').
allow_origin_regex = None
if "*" in allowed_origins:
    allowed_origins = [origin for origin in allowed_origins if origin != "*"]
    allow_origin_regex = r"https?://.*"
    logger.warning("CORS wildcard detected; using allow_origin_regex for credentialed requests")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=allow_origin_regex,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add camelCase middleware for JSON responses
# Note: Middleware order matters - CamelCase runs after CORS
app.add_middleware(CamelCaseMiddleware)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Logs all incoming requests for debugging.

    This middleware runs FIRST on requests (added last = runs first).
    Helps identify if requests are reaching the server at all.
    """

    async def dispatch(self, request: Request, call_next):
        # Skip WebSocket connections - BaseHTTPMiddleware interferes with upgrade
        if request.headers.get("upgrade", "").lower() == "websocket":
            logger.info(f">>> WEBSOCKET UPGRADE: {request.url.path}")
            return await call_next(request)

        start_time = time.time()
        logger.info(f">>> INCOMING: {request.method} {request.url.path}")

        try:
            response = await call_next(request)
            elapsed = time.time() - start_time
            logger.info(f"<<< RESPONSE: {request.method} {request.url.path} [{response.status_code}] ({elapsed:.3f}s)")
            return response
        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(f"!!! ERROR: {request.method} {request.url.path} - {e} ({elapsed:.3f}s)")
            raise


# Add request logging middleware (added last = runs first on request)
app.add_middleware(RequestLoggingMiddleware)

# Add WebSocket logging middleware (ASGI-level, catches websocket scopes that
# BaseHTTPMiddleware misses).
app.add_middleware(WebSocketLoggingMiddleware)

# Outermost: requests under BASE_PATH (e.g. /thirdwheel) reach the same routes.
app.add_middleware(BasePathMiddleware, base_path=settings.BASE_PATH)

_WEB_INDEX = os.path.join(settings.WEB_DIST_DIR, "index.html") if settings.WEB_DIST_DIR else ""
SERVE_WEB = bool(_WEB_INDEX) and os.path.isfile(_WEB_INDEX)


# Add validation exception handler for debugging
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Custom handler for request validation errors.
    Logs detailed error information to help debug issues.
    """
    # Never log request bodies: they can contain someone's private words.
    logger.error(f"Validation error for {request.method} {request.url.path}")
    logger.error(
        "Validation errors: %s",
        [{"loc": e.get("loc"), "type": e.get("type")} for e in exc.errors()],
    )

    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors()},
    )


# Register API routes
app.include_router(
    auth_routes.router,
    prefix="/api/auth",
    tags=["auth"]
)

# Before the users router so "/me/context-graph" is never read as a user id.
app.include_router(
    context_graph_routes.router,
    prefix="/api/users",
    tags=["context-graph"]
)

app.include_router(
    users.router,
    prefix="/api/users",
    tags=["users"]
)

app.include_router(
    groups.router,
    prefix="/api/groups",
    tags=["groups"]
)

app.include_router(
    sessions.router,
    prefix="/api/sessions",
    tags=["sessions"]
)

app.include_router(
    checkins.router,
    prefix="/api/checkins",
    tags=["checkins"]
)

app.include_router(
    tasks.router,
    prefix="/api/tasks",
    tags=["tasks"]
)

app.include_router(
    notifications.router,
    prefix="/api/notifications",
    tags=["notifications"]
)

app.include_router(
    websocket.router,
    tags=["websocket"]
)


@app.get("/")
async def root():
    """The web app when one is configured; otherwise a health check."""
    if SERVE_WEB:
        return FileResponse(_WEB_INDEX, headers={"Cache-Control": "no-cache"})
    return {
        "status": "healthy",
        "service": "third-wheel-api",
        "version": "1.0.0",
        "environment": settings.ENVIRONMENT
    }


@app.get("/health")
async def health_check():
    """
    Detailed health check endpoint.

    Returns 200 for Railway while surfacing database schema initialization
    status in the response body.
    """
    schema_status = schema_startup_status["status"]
    database_status = {
        "not_started": "pending",
        "running": "initializing",
        "ready": "connected",
        "failed": "unavailable",
    }.get(schema_status, "unknown")

    body = {
        "status": "healthy" if schema_status != "failed" else "unhealthy",
        "database": database_status,
        "schema_init": schema_startup_status,
        "llm_service": "configured" if llm_client.is_configured() else "missing_api_key",
    }
    if schema_status == "failed":
        return JSONResponse(status_code=503, content=convert_keys_to_camel(body))
    return body


@app.get("/auth-callback", response_class=HTMLResponse)
async def auth_callback():
    """
    Email confirmation callback page.

    This page is shown to users who confirm their email on mobile devices
    that can't handle deep links (e.g., Expo Go development).

    For standalone builds (.ipa, App Store), the deep link thirdwheel://auth-callback
    will open the app directly instead of showing this page.
    """
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Email Confirmed - Third Wheel</title>
        <style>
            * { box-sizing: border-box; margin: 0; padding: 0; }
            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                background: linear-gradient(135deg, #FFF9F7 0%, #FFE5E5 100%);
                min-height: 100vh;
                display: flex;
                align-items: center;
                justify-content: center;
                padding: 20px;
            }
            .container {
                background: white;
                border-radius: 16px;
                padding: 40px;
                text-align: center;
                max-width: 400px;
                box-shadow: 0 4px 20px rgba(0,0,0,0.1);
            }
            .icon {
                width: 80px;
                height: 80px;
                background: #FFE5E5;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                margin: 0 auto 24px;
                font-size: 40px;
            }
            h1 {
                color: #333;
                font-size: 24px;
                margin-bottom: 12px;
            }
            p {
                color: #666;
                font-size: 16px;
                line-height: 1.5;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="icon">✓</div>
            <h1>Email Confirmed!</h1>
            <p>Your email has been verified successfully. You can now return to the Third Wheel app and log in.</p>
        </div>
    </body>
    </html>
    """


# Last, so every API route above wins: the web app's files and screens.
if SERVE_WEB:
    app.mount("/", WebApp(directory=settings.WEB_DIST_DIR, html=True), name="web")


if __name__ == "__main__":
    import uvicorn

    # Use PORT from environment (Railway provides this) or default to 8000
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=port,
        reload=settings.ENVIRONMENT == "development"
    )
