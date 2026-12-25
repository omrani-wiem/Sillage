"""HTTP API: POST /ask {"question": "..."} and GET /health."""

from __future__ import annotations

import json

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .agents import Agent
from .service import to_response
from .telemetry import Tracer

MAX_QUESTION_LENGTH = 2000


def create_api(agent: Agent, tracer: Tracer) -> Starlette:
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

    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    return Starlette(
        routes=[Route("/ask", ask, methods=["POST"]), Route("/health", health, methods=["GET"])]
    )
