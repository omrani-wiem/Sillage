"""Core data types: nodes, edges, and the atomic facts derived from them."""

from __future__ import annotations

from dataclasses import dataclass, field

Value = str | int | float


@dataclass(frozen=True)
class Fact:
    """Smallest citable unit of the graph.

    Three shapes, all with a readable id that can be looked up again later:
      L-0007#received_on          a property of an entity
      L-0007>USED_IN>B-0010       a relation
      L-0007>USED_IN>B-0010#quantity_kg   a property of a relation
    """

    id: str
    subject: str
    predicate: str
    object: str | None = None
    value: Value | None = None


@dataclass(frozen=True)
class Node:
    key: str
    kind: str
    properties: dict[str, Value] = field(default_factory=dict, hash=False)

    @property
    def label(self) -> str:
        return str(self.properties.get("name", self.key))

    def facts(self) -> list[Fact]:
        return [
            Fact(f"{self.key}#{name}", self.key, name, value=value)
            for name, value in self.properties.items()
        ]


@dataclass(frozen=True)
class Edge:
    source: str
    predicate: str
    target: str
    properties: dict[str, Value] = field(default_factory=dict, hash=False)

    @property
    def id(self) -> str:
        return f"{self.source}>{self.predicate}>{self.target}"

    def facts(self) -> list[Fact]:
        return [Fact(self.id, self.source, self.predicate, object=self.target)] + [
            Fact(f"{self.id}#{name}", self.source, name, object=self.target, value=value)
            for name, value in self.properties.items()
        ]


@dataclass
class Graph:
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)


def parse_fact_id(fact_id: str) -> tuple[str, str | None]:
    """Split a fact id into (node key or edge id, property name or None)."""
    owner, _, prop = fact_id.partition("#")
    return owner, prop or None
