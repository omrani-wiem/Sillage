"""Wires the pieces together from the settings. Used by the CLI and by AgentCore."""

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
    from .agents.claude import ClaudeAgent, create_client

    return ClaudeAgent(
        create_client(settings), target, verifier, settings.model, settings.effort, tracer
    )


def to_response(result: RunResult) -> dict[str, Any]:
    """What a caller sees. Withheld claims are counted, never shown as answers."""
    return {
        "status": result.status,
        "claims": [claim.model_dump() for claim in result.claims],
        "withheld_claims": len(result.withheld),
        "detail": result.detail,
        "metrics": {
            "latency_s": round(result.latency_s, 3),
            "cost_usd": result.usage.cost_usd,
            "input_tokens": result.usage.input_tokens,
            "output_tokens": result.usage.output_tokens,
            "cache_read_tokens": result.usage.cache_read_tokens,
            "model_calls": result.model_calls,
            "tool_calls": len(result.tool_calls),
            "submissions": result.submissions,
        },
    }
