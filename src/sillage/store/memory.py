"""In-memory store: no server needed, used by tests, CI and the offline demo."""

from __future__ import annotations

from collections import defaultdict

from ..embedding import Embedder, HashingEmbedder, node_text
from ..model import Edge, Graph, Node, Value
from .base import Hop


class MemoryStore:
    def __init__(self, embedder: Embedder | None = None) -> None:
        self._embedder = embedder or HashingEmbedder()
        self.load(Graph())

    def load(self, graph: Graph) -> None:
        self._nodes = {n.key: n for n in sorted(graph.nodes, key=lambda n: n.key)}
        self._edges = {e.id: e for e in sorted(graph.edges, key=lambda e: e.id)}
        self._out: dict[tuple[str, str], list[Edge]] = defaultdict(list)
        self._in: dict[tuple[str, str], list[Edge]] = defaultdict(list)
        for edge in self._edges.values():
            self._out[edge.source, edge.predicate].append(edge)
            self._in[edge.target, edge.predicate].append(edge)
        self._vectors = {k: self._embedder.embed(node_text(n)) for k, n in self._nodes.items()}

    def node(self, key: str) -> Node | None:
        return self._nodes.get(key)

    def nodes(self, keys: list[str]) -> dict[str, Node]:
        return {k: self._nodes[k] for k in keys if k in self._nodes}

    def edge(self, source: str, predicate: str, target: str) -> Edge | None:
        return self._edges.get(f"{source}>{predicate}>{target}")

    def find_nodes(self, kind: str, where: dict[str, Value]) -> list[Node]:
        return [
            n
            for n in self._nodes.values()
            if n.kind == kind and all(n.properties.get(k) == v for k, v in where.items())
        ]

    def all_nodes(self) -> list[Node]:
        return list(self._nodes.values())

    def edges_of(self, key: str) -> list[Edge]:
        return [e for e in self._edges.values() if key in (e.source, e.target)]

    def paths(self, start: str, hops: list[Hop]) -> list[list[Edge]]:
        frontier: list[tuple[str, list[Edge]]] = [(start, [])]
        for hop in hops:
            index = self._out if hop.forward else self._in
            frontier = [
                (edge.target if hop.forward else edge.source, path + [edge])
                for key, path in frontier
                for edge in index.get((key, hop.predicate), [])
            ]
        return sorted((path for _, path in frontier), key=lambda p: [e.id for e in p])

    def search(self, text: str, kind: str | None, limit: int) -> list[tuple[Node, float]]:
        query = self._embedder.embed(text)
        scored = [
            (node, sum(a * b for a, b in zip(query, self._vectors[key], strict=True)))
            for key, node in self._nodes.items()
            if kind is None or node.kind == kind
        ]
        return sorted(scored, key=lambda item: (-item[1], item[0].key))[:limit]
