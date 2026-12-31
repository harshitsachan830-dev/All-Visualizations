"""Process-local workspace state for the interactive lab."""
from __future__ import annotations

from asyncio import Lock
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import monotonic
from typing import Any
from uuid import UUID, uuid4

import pandas as pd
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse

IDLE_SECONDS = 60 * 60
MAX_WORKSPACES = 24


@dataclass
class Workspace:
    frame: pd.DataFrame | None = None
    dataset_name: str = "Uploaded dataset"
    model: Any = None
    model_task: str | None = None
    target_name: str | None = None
    feature_names: list[str] = field(default_factory=list)
    categorical_names: list[str] = field(default_factory=list)
    training_defaults: dict[str, Any] = field(default_factory=dict)
    category_sentinels: dict[str, str] = field(default_factory=dict)
    active_result: dict[str, Any] | None = None
    validation_pool: Any = None
    validation_features: pd.DataFrame | None = None
    validation_targets: pd.Series | None = None
    experiments: list[dict[str, Any]] = field(default_factory=list)
    instance_id: str = field(default_factory=lambda: str(uuid4()))
    initialized: bool = False
    last_seen: float = field(default_factory=monotonic)
    lock: Lock = field(default_factory=Lock)


# Headerless calls keep the original local API workflow. The browser always sends
# a workspace ID and never selects this state, even if storage is unavailable.
default_workspace = Workspace()
active_workspace: ContextVar[Workspace] = ContextVar("active_workspace", default=default_workspace)


class WorkspaceMiddleware:
    def __init__(self, app, initialize):
        self.app = app
        self.initialize = initialize
        self.sessions: dict[str, Workspace] = {}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/api/") or scope["method"] == "OPTIONS":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        key = request.headers.get("X-Lab-Workspace")
        if key is None:
            state = default_workspace
        else:
            try:
                if len(key) != 36 or str(UUID(key, version=4)) != key:
                    raise ValueError
            except ValueError:
                response = JSONResponse({"detail": "Invalid workspace identifier. Reload the lab."}, status_code=400)
                await response(scope, receive, send)
                return
            now = monotonic()
            for identifier, session in tuple(self.sessions.items()):
                if not session.lock.locked() and now - session.last_seen >= IDLE_SECONDS:
                    del self.sessions[identifier]
            state = self.sessions.get(key)
            if state is None:
                if len(self.sessions) >= MAX_WORKSPACES:
                    response = JSONResponse({"detail": "The lab is at workspace capacity. Try again later."}, status_code=503)
                    await response(scope, receive, send)
                    return
                state = self.sessions[key] = Workspace()

        async with state.lock:
            token = active_workspace.set(state)
            try:
                if not state.initialized:
                    await run_in_threadpool(self.initialize)
                    state.initialized = True
                async def send_uncached(message):
                    if message["type"] == "http.response.start":
                        message["headers"] = [
                            (name, value) for name, value in message.get("headers", [])
                            if name.lower() != b"cache-control"
                        ] + [(b"cache-control", b"no-store")]
                    await send(message)
                await self.app(scope, receive, send_uncached)
            finally:
                state.last_seen = monotonic()
                active_workspace.reset(token)
