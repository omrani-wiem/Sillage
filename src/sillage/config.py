"""Settings read from environment variables. See .env.example."""

from __future__ import annotations

import os
from dataclasses import dataclass

from .dataset import build_graph
from .store import GraphStore, MemoryStore


@dataclass(frozen=True)
class Settings:
    aws_region: str
    model: str
    fallback_model: str
    effort: str
    neo4j_uri: str | None
    neo4j_user: str
    neo4j_password: str
    embedder: str
    mcp_url: str | None

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ.get
        return cls(
            aws_region=env("AWS_REGION", "eu-west-1"),
            model=env("SILLAGE_MODEL", "global.anthropic.claude-opus-5-6"),
            fallback_model=env("SILLAGE_FALLBACK_MODEL", "global.anthropic.claude-opus-4-8"),
            effort=env("SILLAGE_EFFORT", "medium"),
            neo4j_uri=env("NEO4J_URI") or None,
            neo4j_user=env("NEO4J_USER", "neo4j"),
            neo4j_password=env("NEO4J_PASSWORD", "sillage-local"),
            embedder=env("SILLAGE_EMBEDDER", "hashing"),
            mcp_url=env("SILLAGE_MCP_URL") or None,
        )


def open_store(settings: Settings) -> GraphStore:
    """Neo4j when NEO4J_URI is set, otherwise the synthetic dataset in memory."""
    if settings.embedder == "titan":
        from .embedding import TitanEmbedder

        embedder = TitanEmbedder(settings.aws_region)
    elif settings.embedder == "hashing":
        embedder = None
    else:
        raise ValueError(f"SILLAGE_EMBEDDER must be hashing or titan, not {settings.embedder}")
    if settings.neo4j_uri:
        from .store.neo4j import Neo4jStore

        return Neo4jStore(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password, embedder
        )
    store = MemoryStore(embedder)
    store.load(build_graph())
    return store
