"""Loopback-only web adapter. Never call the LLM outside GuardedChatbot.ask."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

STATIC = Path(__file__).resolve().parent / "static"
MAX_QUESTION = 4000
MAX_SESSIONS = 16
SESSION_TTL = 3600
MAX_TURNS = 12
ACTIONS = {"answer", "redirect", "refuse", "emergency", "no_support"}
MODELS = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=MAX_QUESTION)

    @field_validator("question")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Empty question")
        return value.strip()


def build_default(model: str, timeout: float):
    from scripts.ask import build_chatbot
    return build_chatbot(provider="groq", model=model, timeout=timeout)


def provider_error(exc: Exception):
    # The Step 6.11 class exposes sanitized metadata. Do not return arbitrary
    # exception messages, HTTP bodies, debug output, or headers to the browser.
    from guardrails.groq_reliability import GroqProviderError
    if not isinstance(exc, GroqProviderError):
        return None
    category = exc.category
    messages = {
        "groq_rate_limit": "Groq rate limit reached. Try again after your quota recovers.",
        "groq_auth": "Groq authentication failed. Check GROQ_API_KEY in the server terminal.",
        "groq_access": "Groq denied access. Check your provider settings.",
        "groq_model_missing": "The configured Groq model is unavailable.",
        "groq_server_error": "Groq is temporarily unavailable. Try again later.",
        "groq_network": "Cannot reach Groq. Check your network connection.",
        "timeout": "The generation request timed out. Try again later.",
        "groq_bad_response": "Groq returned an unexpected response. No answer was published.",
        "groq_http_error": "Groq rejected the request. Check provider settings.",
        "groq_local_budget": "The local token budget is exhausted. Check the server settings.",
    }
    message = messages.get(category, "Generation is unavailable. Check the server configuration.")
    details = exc.details
    quota = details.get("quota")
    if quota in {"tokens_per_day", "requests_per_day", "tokens_per_minute", "requests_per_minute", "unknown"}:
        message += " Limit: " + quota.replace("_", " ") + "."
    retry = details.get("retry_after_seconds")
    if type(retry) in (int, float) and 0 <= retry <= 31 * 86400:
        import math
        message += f" Retry after {math.ceil(retry)} seconds."
    return (429 if category in {"groq_rate_limit", "groq_local_budget"} else 503, message)


def create_app(*, model: str = MODELS[0], port: int = 8000, timeout: float = 90.0,
               factory: Callable | None = None) -> FastAPI:
    if model not in MODELS:
        raise ValueError("Choose a supported GPT-OSS model")
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    allowed_origins = {"http://" + host for host in allowed_hosts}
    sessions: dict[str, tuple[float, list[dict]]] = {}
    session_lock = threading.Lock()
    inference_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        bot = (factory or build_default)(model, timeout)
        app.state.bot = bot
        try:
            yield
        finally:
            close = getattr(getattr(bot, "generator", None), "close", None)
            if callable(close):
                close()
            sessions.clear()

    app = FastAPI(title="Local Medical Chat", docs_url=None, redoc_url=None,
                  openapi_url=None, lifespan=lifespan)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host", "").lower()
        origin = request.headers.get("origin")
        if host not in allowed_hosts or (origin is not None and origin not in allowed_origins):
            return JSONResponse({"error": "Local access only."}, status_code=403)
        if request.method == "POST":
            # No cross-origin CORS, no browser form submissions, and a bounded body.
            if origin not in allowed_origins or request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
                return JSONResponse({"error": "Same-origin JSON requests only."}, status_code=403)
            length = request.headers.get("content-length", "")
            if not length.isascii() or not length.isdecimal() or len(length) > 6:
                return JSONResponse({"error": "Request length required."}, status_code=411)
            if int(length) > 32768:
                return JSONResponse({"error": "Request too large."}, status_code=413)
        response = await call_next(request)
        response.headers.update({
            "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
        })
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        # Default validation responses can echo the input; do not echo it.
        return JSONResponse({"error": "Enter a non-empty question of at most 4000 characters."}, status_code=422)

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    def session_id(request: Request) -> str:
        key = request.headers.get("x-chat-session", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", key):
            raise HTTPException(404, "Chat session expired. Clear the console to start a new chat.")
        return key

    def prune(now):
        for key, (last, _) in list(sessions.items()):
            if now - last > SESSION_TTL:
                sessions.pop(key, None)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/terminal.css")
    def css():
        return FileResponse(STATIC / "terminal.css", media_type="text/css")

    @app.get("/terminal.js")
    def js():
        return FileResponse(STATIC / "terminal.js", media_type="application/javascript")

    @app.get("/api/status")
    def status():
        return {"status": "ready", "model": model, "provider": "groq"}

    @app.get("/api/usage")
    def usage(request: Request):
        key = session_id(request)
        with session_lock:
            prune(time.monotonic())
            if key not in sessions:
                raise HTTPException(404, "Chat session expired.")
        snapshot = getattr(app.state.bot.generator, "usage_status", None)
        if not callable(snapshot):
            return {"available": False}
        try:
            data = snapshot()
            # Explicit allowlist; never expose raw provider data or credentials.
            def count(value):
                return value if type(value) is int and 0 <= value <= 10**12 else None
            budget = data.get("budget", {})
            minute = data.get("minute") or {}
            provider = data.get("provider_daily") or {}
            day = budget.get("day_utc")
            return {"available": True, "budget": {
                        "day_utc": day if isinstance(day, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", day) else None,
                        "limit": count(budget.get("limit")), "used": count(budget.get("used"))},
                    "provider_daily": {"limit": count(provider.get("limit")), "used": count(provider.get("used")),
                                       "requested": count(provider.get("requested")), "observed_at": count(provider.get("observed_at")),
                                       "retry_after_seconds": count(provider.get("retry_after_seconds")), "stale": provider.get("stale") is not False},
                    "process_tokens": count(data.get("process_tokens")),
                    "unknown_usage_requests": count(data.get("unknown_usage_requests")),
                    "minute": {"limit": count(minute.get("limit")), "remaining": count(minute.get("remaining")),
                               "age_seconds": count(minute.get("age_seconds")), "stale": minute.get("stale") is not False}}
        except Exception:
            return {"available": False}

    @app.post("/api/session")
    def new_session():
        now = time.monotonic()
        with session_lock:
            prune(now)
            if len(sessions) >= MAX_SESSIONS:
                raise HTTPException(503, "Too many open chat sessions. Clear a session or restart the local server.")
            key = secrets.token_urlsafe(32)
            sessions[key] = (now, [])
        return {"session": key}

    @app.post("/api/clear")
    def clear(request: Request):
        key = session_id(request)
        if not inference_lock.acquire(blocking=False):
            raise HTTPException(409, "A request is in progress. Clear the console after it finishes.")
        try:
            with session_lock:
                sessions.pop(key, None)
            return {"cleared": True}
        finally:
            inference_lock.release()

    @app.post("/api/chat")
    def chat(body: Question, request: Request):
        key = session_id(request)
        if not inference_lock.acquire(blocking=False):
            raise HTTPException(409, "The local chatbot is busy. Try again when the current request finishes.")
        try:
            with session_lock:
                prune(time.monotonic())
                if key not in sessions:
                    raise HTTPException(404, "Chat session expired. Clear the console to start a new chat.")
                _, history = sessions[key]
                prior = list(history)
            try:
                response = app.state.bot.ask(body.question, history=prior)
                action = response.action.value
                text = response.text
                if action not in ACTIONS or not isinstance(text, str) or not text.strip():
                    raise ValueError("Unexpected guarded response")
            except Exception as exc:
                safe = provider_error(exc)
                if safe:
                    return JSONResponse({"error": safe[1]}, status_code=safe[0])
                # No raw tracebacks in browser or question text in console.
                print(f"Local chat request failed: {type(exc).__name__}", flush=True)
                return JSONResponse({"error": "The guarded chatbot could not complete this request. No answer was published."}, status_code=503)
            with session_lock:
                # Same role/content representation as scripts/ask.py; history is
                # never accepted from the browser or written by this adapter.
                history = (prior + [{"role": "user", "content": body.question},
                                    {"role": "assistant", "content": text}])[-2 * MAX_TURNS:]
                sessions[key] = (time.monotonic(), history)
            return {"action": action, "text": text}
        finally:
            inference_lock.release()

    return app
