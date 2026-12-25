"""Web interface at /, and the HTTP API behind it: POST /ask, GET /entities, GET /health."""

from __future__ import annotations

import json
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from .agents import Agent
from .service import to_response
from .store import GraphStore
from .telemetry import Tracer

MAX_QUESTION_LENGTH = 2000
PAGE = Path(__file__).parent / "web" / "index.html"


def create_api(agent: Agent, store: GraphStore, tracer: Tracer) -> Starlette:
    async def ask(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = None
        question = body.get("question") if isinstance(body, dict) else None
        if not isinstance(question, str) or not question.strip():
            return JSONResponse({"error": 'send {"question": "..."}'}, status_code=400)
        if len(question) > MAX_QUESTION_LENGTH:
            message = f"the limit is {MAX_QUESTION_LENGTH} characters"
            return JSONResponse({"error": message}, status_code=413)
        result = await agent.ask(question)
        tracer.flush()
        return JSONResponse(to_response(result), 503 if result.status == "failed" else 200)

    async def page(_: Request) -> FileResponse:
        return FileResponse(PAGE)

    def entities(_: Request) -> JSONResponse:
        """Names and classes, so that the page can describe the keys found in the evidence."""
        return JSONResponse({n.key: {"kind": n.kind, "label": n.label} for n in store.all_nodes()})

    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    return Starlette(
        routes=[
            Route("/", page, methods=["GET"]),
            Route("/ask", ask, methods=["POST"]),
            Route("/entities", entities, methods=["GET"]),
            Route("/health", health, methods=["GET"]),
        ]
    )
