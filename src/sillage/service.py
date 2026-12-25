"""Wires the pieces together from the settings. Used by the CLI and the API."""

from __future__ import annotations

from typing import Any

from .agents import Agent, RunResult
from .config import Settings
from .grounding import Verifier
from .mcp_server import create_server
from .store import GraphStore
from .telemetry import Tracer


def create_agent(name: str, settings: Settings, store: GraphStore, tracer: Tracer) -> Agent:
    target = settings.mcp_url or create_server(store)
    verifier = Verifier(store)
    if name == "reference":
        from .agents.reference import ReferenceAgent

        return ReferenceAgent(target, verifier)
    from ollama import AsyncClient

    from .agents.local import LocalAgent

    client = AsyncClient(host=settings.ollama_url, timeout=300)
    return LocalAgent(client, target, verifier, settings.model, settings.context_tokens, tracer)


def to_response(result: RunResult) -> dict[str, Any]:
    """What a caller sees. Withheld claims are counted, never shown as answers."""
    return {
        "status": result.status,
        "claims": [claim.model_dump() for claim in result.claims],
        "withheld_claims": len(result.withheld),
        "detail": result.detail,
        "metrics": {
            "latency_s": round(result.latency_s, 3),
            "input_tokens": result.usage.input_tokens,
            "output_tokens": result.usage.output_tokens,
            "model_calls": result.model_calls,
            "tool_calls": len(result.tool_calls),
            "submissions": result.submissions,
        },
    }
