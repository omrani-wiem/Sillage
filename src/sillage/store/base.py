"""Contract shared by the in-memory store and Neo4j."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..model import Edge, Fact, Graph, Node, Value, parse_fact_id


@dataclass(frozen=True)
class Hop:
    """One step of a path. `forward` follows the relation from source to target."""

    predicate: str
    forward: bool = True


class GraphStore(Protocol):
    def load(self, graph: Graph) -> None: ...

    def node(self, key: str) -> Node | None: ...

    def nodes(self, keys: list[str]) -> dict[str, Node]: ...

    def edge(self, source: str, predicate: str, target: str) -> Edge | None: ...

    def find_nodes(self, kind: str, where: dict[str, Value]) -> list[Node]:
        """All nodes of a class whose properties equal `where`, sorted by key."""
        ...

    def all_nodes(self) -> list[Node]: ...

    def edges_of(self, key: str) -> list[Edge]:
        """Every relation touching an entity, sorted by id."""
        ...

    def paths(self, start: str, hops: list[Hop]) -> list[list[Edge]]:
        """Every path from `start` that follows all the hops, sorted."""
        ...

    def search(self, text: str, kind: str | None, limit: int) -> list[tuple[Node, float]]:
        """Vector search. Approximate by nature, so never usable as proof of completeness."""
        ...


def get_fact(store: GraphStore, fact_id: str) -> Fact | None:
    """Look a fact up in the graph itself, trusting nothing but its id."""
    owner, prop = parse_fact_id(fact_id)
    parts = owner.split(">")
    if len(parts) == 3:
        found: Node | Edge | None = store.edge(*parts)
    elif len(parts) == 1:
        found = store.node(owner)
    else:
        return None
    if found is None:
        return None
    return next((fact for fact in found.facts() if fact.id == fact_id), None)
