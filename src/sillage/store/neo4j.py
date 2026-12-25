"""Neo4j store. Every value is passed as a query parameter.

Labels and relation types cannot be parameters in Cypher, so they are checked against the ontology
before being placed in a query.
"""

from __future__ import annotations

from collections import defaultdict

from neo4j import Driver, GraphDatabase

from ..embedding import Embedder, HashingEmbedder, node_text
from ..model import Edge, Graph, Node, Value
from ..ontology import load_ontology
from .base import Hop

INDEX = "entity_embedding"


class Neo4jStore:
    def __init__(
        self, uri: str, user: str, password: str, embedder: Embedder | None = None
    ) -> None:
        self._driver: Driver = GraphDatabase.driver(uri, auth=(user, password))
        self._embedder = embedder or HashingEmbedder()
        self._ontology = load_ontology()

    def close(self) -> None:
        self._driver.close()

    def _run(self, query: str, **parameters) -> list:
        return self._driver.execute_query(query, parameters).records

    def _kind(self, kind: str) -> str:
        if kind not in self._ontology.classes:
            raise ValueError(f"unknown class {kind}")
        return kind

    def _predicate(self, predicate: str) -> str:
        if predicate not in self._ontology.relations:
            raise ValueError(f"unknown relation {predicate}")
        return predicate

    def load(self, graph: Graph) -> None:
        """Replace the Sillage graph. Refuses a database holding data Sillage did not create."""
        foreign = self._run("MATCH (n) WHERE NOT n:Entity RETURN count(n) AS n")[0]["n"]
        if foreign:
            raise RuntimeError(f"the database holds {foreign} foreign nodes; use an empty one")
        self._run(
            "CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (n:Entity) REQUIRE n.key IS UNIQUE"
        )
        # An existing index keeps the vector size of the embedder it was created for.
        self._run(f"DROP INDEX {INDEX} IF EXISTS")
        self._run(
            f"CREATE VECTOR INDEX {INDEX} IF NOT EXISTS FOR (n:Entity) ON n.embedding "
            "OPTIONS {indexConfig: {`vector.dimensions`: $dimensions, "
            "`vector.similarity_function`: 'cosine'}}",
            dimensions=self._embedder.dimensions,
        )
        self._run("MATCH (n:Entity) DETACH DELETE n")
        nodes: dict[str, list[dict]] = defaultdict(list)
        for n in graph.nodes:
            embedding = self._embedder.embed(node_text(n))
            nodes[self._kind(n.kind)].append(
                {"key": n.key, "properties": n.properties, "embedding": embedding}
            )
        for kind, rows in nodes.items():
            self._run(
                f"UNWIND $rows AS row CREATE (n:Entity:{kind}) "
                "SET n = row.properties, n.key = row.key, n.embedding = row.embedding",
                rows=rows,
            )
        edges: dict[str, list[dict]] = defaultdict(list)
        for e in graph.edges:
            edges[self._predicate(e.predicate)].append(
                {"source": e.source, "target": e.target, "properties": e.properties}
            )
        for predicate, rows in edges.items():
            self._run(
                "UNWIND $rows AS row "
                "MATCH (a:Entity {key: row.source}), (b:Entity {key: row.target}) "
                f"CREATE (a)-[r:{predicate}]->(b) SET r = row.properties",
                rows=rows,
            )
        self._run("CALL db.awaitIndexes(60)")

    @staticmethod
    def _to_node(record_node) -> Node:
        properties = dict(record_node)
        key = properties.pop("key")
        properties.pop("embedding", None)
        kind = next(label for label in record_node.labels if label != "Entity")
        return Node(key, kind, properties)

    @staticmethod
    def _to_edge(relation) -> Edge:
        return Edge(
            relation.start_node["key"], relation.type, relation.end_node["key"], dict(relation)
        )

    def node(self, key: str) -> Node | None:
        return self.nodes([key]).get(key)

    def nodes(self, keys: list[str]) -> dict[str, Node]:
        records = self._run("MATCH (n:Entity) WHERE n.key IN $keys RETURN n", keys=keys)
        found = {r["n"]["key"]: self._to_node(r["n"]) for r in records}
        return {k: found[k] for k in keys if k in found}

    def edge(self, source: str, predicate: str, target: str) -> Edge | None:
        records = self._run(
            "MATCH (a:Entity {key: $source})-[r]->(b:Entity {key: $target}) "
            "WHERE type(r) = $predicate RETURN a, r, b",
            source=source,
            predicate=predicate,
            target=target,
        )
        return self._to_edge(records[0]["r"]) if records else None

    def find_nodes(self, kind: str, where: dict[str, Value]) -> list[Node]:
        records = self._run(
            f"MATCH (n:{self._kind(kind)}) "
            "WHERE all(name IN keys($where) WHERE n[name] = $where[name]) "
            "RETURN n ORDER BY n.key",
            where=where,
        )
        return [self._to_node(r["n"]) for r in records]

    def all_nodes(self) -> list[Node]:
        return [
            self._to_node(r["n"]) for r in self._run("MATCH (n:Entity) RETURN n ORDER BY n.key")
        ]

    def edges_of(self, key: str) -> list[Edge]:
        records = self._run("MATCH (a:Entity {key: $key})-[r]-(b) RETURN a, r, b", key=key)
        return sorted((self._to_edge(r["r"]) for r in records), key=lambda e: e.id)

    def paths(self, start: str, hops: list[Hop]) -> list[list[Edge]]:
        """The whole traversal is one Cypher query, whatever the number of hops."""
        pattern = "(n0:Entity {key: $start})"
        for i, hop in enumerate(hops):
            left, right = ("-", "->") if hop.forward else ("<-", "-")
            pattern += f"{left}[r{i}:{self._predicate(hop.predicate)}]{right}(n{i + 1}:Entity)"
        records = self._run(f"MATCH p = {pattern} RETURN p", start=start)
        paths = [[self._to_edge(r) for r in record["p"].relationships] for record in records]
        return sorted(paths, key=lambda p: [e.id for e in p])

    def search(self, text: str, kind: str | None, limit: int) -> list[tuple[Node, float]]:
        # The index is approximate and ranks all classes together: fetch many more candidates than
        # needed, then filter on the class and recompute exact scores.
        records = self._run(
            "CALL db.index.vector.queryNodes($index, $fetch, $vector) YIELD node "
            "WHERE $kind IS NULL OR $kind IN labels(node) "
            "WITH node, vector.similarity.cosine(node.embedding, $vector) AS score "
            "RETURN node, score ORDER BY score DESC, node.key LIMIT $limit",
            index=INDEX,
            fetch=200 if kind is None else 1000,
            vector=self._embedder.embed(text),
            kind=kind,
            limit=limit,
        )
        # Neo4j reports cosine as (1 + cos) / 2; convert back to match the memory store.
        return [(self._to_node(r["node"]), 2 * r["score"] - 1) for r in records]
