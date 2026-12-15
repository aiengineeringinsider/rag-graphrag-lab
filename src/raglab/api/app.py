"""The FastAPI application factory (Chapter 20).

No ``from __future__ import annotations`` here: FastAPI reads the dependency
aliases declared inside ``create_app`` at runtime.
"""

import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from raglab import __version__
from raglab.api.service import Answer, RAGService
from raglab.core.errors import AccessDeniedError
from raglab.core.types import Message
from raglab.security.auth import Principal

Authenticate = Callable[[str], Principal]
Hook = Callable[[], None]
MAX_QUESTION_CHARS = 2000
MAX_HISTORY_TURNS = 8


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=MAX_QUESTION_CHARS)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    history: list[Turn] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)


class QueryResponse(BaseModel):
    text: str
    citations: list[str]
    abstained: bool
    request_id: str
    latency_ms: float


def _history(req: QueryRequest) -> list[Message]:
    return [
        Message(role="user" if t.role == "user" else "assistant", content=t.content)
        for t in req.history
    ]


def _sse(answer: Answer) -> Iterator[str]:
    for sentence in answer.text.split(". "):
        yield f"data: {json.dumps({'delta': sentence})}\n\n"
    yield f"data: {json.dumps({'done': True, 'citations': answer.citations})}\n\n"


# region book: ch20-fastapi-application-factory
def create_app(
    service: RAGService,
    authenticate: Authenticate,
    *,
    on_startup: Hook | None = None,
    on_shutdown: Hook | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if on_startup:
            on_startup()  # open database and Redis pools here
        yield
        if on_shutdown:
            on_shutdown()  # drain and close them here

    app = FastAPI(title="raglab", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        response = await call_next(request)
        response.headers["x-request-id"] = rid
        return response

    def principal(authorization: Annotated[str, Header()] = "") -> Principal:
        try:
            return authenticate(authorization.removeprefix("Bearer ").strip())
        except AccessDeniedError as exc:
            raise HTTPException(status_code=401, detail="invalid or missing token") from exc

    User = Annotated[Principal, Depends(principal)]  # noqa: N806 (type alias)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}  # liveness: the process answers, nothing more

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        checks = service.ready()
        status = 200 if all(checks.values()) else 503
        return JSONResponse({"ready": status == 200, "checks": checks}, status_code=status)

    @app.post("/v1/query", response_model=QueryResponse)
    async def query(req: QueryRequest, user: User) -> QueryResponse:
        out = await run_in_threadpool(service.answer, req.question, user, _history(req))
        return QueryResponse(
            text=out.text,
            citations=out.citations,
            abstained=out.abstained,
            request_id=out.request_id,
            latency_ms=out.latency_ms,
        )

    @app.post("/v1/query/stream")
    async def query_stream(req: QueryRequest, user: User) -> StreamingResponse:
        # Validate first, then stream: never stream text that may fail citation checks.
        out = await run_in_threadpool(service.answer, req.question, user, _history(req))
        return StreamingResponse(_sse(out), media_type="text/event-stream")

    return app


# endregion
