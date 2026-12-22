"""HTTP API and web UI."""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import __version__, metrics
from .config import Settings
from .i18n import LANGUAGES, resolve_language
from .index import HybridIndex
from .llm import ModelClient, ModelError, OllamaClient
from .pipeline import Pipeline, Result, Status, Token
from .sessions import Session, SessionStore

log = logging.getLogger("seniorcare.api")
STATIC = Path(__file__).parent / "static"
MAX_BODY_BYTES = 32_768
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=8000)
    language: str = Field("en", max_length=20)
    session_id: str | None = Field(None, max_length=64)

    @field_validator("message")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message is blank")
        return value.strip()

    @field_validator("language")
    @classmethod
    def supported(cls, value: str) -> str:
        return resolve_language(value).code


class RateLimiter:
    """Sliding one-minute window per client address."""

    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic) -> None:
        self._limit = per_minute
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    def allow(self, key: str) -> bool:
        now = self._clock()
        if len(self._hits) > 10_000:  # drop idle clients so memory stays bounded
            self._hits = {k: v for k, v in self._hits.items() if v and v[-1] > now - 60}
        window = self._hits.setdefault(key, deque())
        while window and window[0] <= now - 60:
            window.popleft()
        if len(window) >= self._limit:
            return False
        window.append(now)
        return True


class BodyLimit:
    """Reject oversized request bodies, including chunked ones with no Content-Length."""

    def __init__(self, app: ASGIApp, limit: int) -> None:
        self.app, self.limit = app, limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        body = bytearray()
        more = True
        while more:
            message = await receive()
            if message["type"] != "http.request":
                return
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > self.limit:
                await JSONResponse({"detail": "Request body too large"}, 413)(scope, receive, send)
                return
        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)


def create_app(
    settings: Settings | None = None,
    client: ModelClient | None = None,
    index: HybridIndex | None = None,
) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        model = client or OllamaClient(settings)
        search = index or HybridIndex(settings.index_path, settings.embed_model)
        app.state.pipeline = Pipeline(settings, model, search)
        yield
        await model.close()

    app = FastAPI(title="SeniorCare Ally", version=__version__, lifespan=lifespan)
    app.add_middleware(BodyLimit, limit=MAX_BODY_BYTES)
    sessions = SessionStore(settings.session_ttl_s, settings.max_sessions, settings.max_history_turns)
    limiter = RateLimiter(settings.rate_limit_per_minute)
    slots = asyncio.Semaphore(settings.max_concurrent_generations)
    app.state.sessions = sessions

    @app.middleware("http")
    async def observe(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request_id = uuid.uuid4().hex
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        # The interactive API docs load assets from a CDN, so the CSP is not applied to them.
        if request.url.path not in ("/docs", "/redoc"):
            response.headers.update(SECURITY_HEADERS)
        log.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "method": request.method,
                    "route": getattr(request.scope.get("route"), "path", "unmatched"),
                    "status": response.status_code,
                    "ms": int((time.perf_counter() - started) * 1000),
                }
            )
        )
        return response

    def authorise(x_api_key: str | None = Header(None)) -> None:
        expected = settings.api_key
        if expected is None:
            return
        supplied = (x_api_key or "").encode()
        if not secrets.compare_digest(supplied, expected.get_secret_value().encode()):
            metrics.REJECTED.labels(reason="auth").inc()
            raise HTTPException(401, "Missing or invalid API key")

    def throttle(request: Request) -> None:
        if not limiter.allow(request.client.host if request.client else "unknown"):
            metrics.REJECTED.labels(reason="rate_limit").inc()
            raise HTTPException(429, "Too many requests", headers={"Retry-After": "60"})

    guarded = [Depends(throttle), Depends(authorise)]

    def check_length(body: ChatRequest) -> None:
        if len(body.message) > settings.max_message_chars:
            raise HTTPException(422, f"message exceeds {settings.max_message_chars} characters")

    async def events(body: ChatRequest, session: Session) -> AsyncIterator[Token | Result]:
        """Run the pipeline under the per-session lock and the global generation limit."""
        pipeline: Pipeline = app.state.pipeline
        language = LANGUAGES[body.language]
        async with session.lock:
            try:
                await asyncio.wait_for(slots.acquire(), settings.queue_timeout_s)
            except TimeoutError:
                metrics.REJECTED.labels(reason="busy").inc()
                yield Result(language.unavailable, Status.ERROR)
                return
            try:
                history = list(session.history)
                async for event in pipeline.stream(body.message, language, history, screened=True):
                    if isinstance(event, Result) and event.status in (Status.ANSWERED, Status.UNCITED):
                        sessions.record(session, body.message, event.text)
                    yield event
            finally:
                slots.release()

    async def urgent_or_none(body: ChatRequest, session: Session) -> Result | None:
        """Screen first. Emergency and crisis replies, and "could not screen" failures, must never
        wait in the generation queue or on a session lock."""
        pipeline: Pipeline = app.state.pipeline
        return await pipeline.screen(body.message, LANGUAGES[body.language], list(session.history))

    @app.post("/api/chat", dependencies=guarded)
    async def chat(body: ChatRequest) -> dict[str, object]:
        check_length(body)
        session = sessions.get_or_create(body.session_id)
        result = await urgent_or_none(body, session)
        if result is None:
            async for event in events(body, session):
                if isinstance(event, Result):
                    result = event
        if result is None or result.status is Status.ERROR:
            raise HTTPException(503, result.text if result else "No result")
        return {"session_id": session.id, **result.to_dict()}

    @app.post("/api/chat/stream", dependencies=guarded)
    async def chat_stream(body: ChatRequest) -> StreamingResponse:
        check_length(body)
        session = sessions.get_or_create(body.session_id)

        def sse(name: str, data: object) -> str:
            return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        async def generate() -> AsyncIterator[str]:
            yield sse("session", {"session_id": session.id})
            urgent = await urgent_or_none(body, session)
            if urgent is not None:
                yield sse("done", urgent.to_dict())
                return
            async for event in events(body, session):
                if isinstance(event, Token):
                    yield sse("token", {"text": event.text})
                else:
                    yield sse("done", event.to_dict())

        return StreamingResponse(generate(), media_type="text/event-stream")

    @app.delete("/api/sessions/{session_id}", status_code=204, dependencies=guarded)
    async def forget(session_id: str) -> None:
        sessions.delete(session_id)

    @app.get("/api/languages")
    async def languages() -> list[dict[str, str]]:
        return [{"code": lang.code, "name": lang.name} for lang in LANGUAGES.values()]

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/ready")
    async def ready() -> JSONResponse:
        pipeline: Pipeline = app.state.pipeline
        try:
            names = await pipeline.client.available_models()
        except ModelError:
            return JSONResponse({"status": "unavailable", "reason": "model backend unreachable"}, 503)
        wanted = (settings.chat_model, settings.embed_model)
        missing = [m for m in wanted if m not in names and f"{m}:latest" not in names]
        if missing:
            return JSONResponse({"status": "unavailable", "missing_models": missing}, 503)
        return JSONResponse({"status": "ready", "chunks": len(pipeline.index.chunks)})

    @app.get("/metrics", dependencies=[Depends(authorise)])
    async def prometheus() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    async def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
