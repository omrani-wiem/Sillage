"""Read-only query tools. Each result can be cited, and re-run later to check it.

There is deliberately no "run any Cypher" tool: a fixed set of parameterised queries can be replayed
by the verifier, cannot write to the graph, and has a known meaning when it returns nothing.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from .model import Edge, Node, Value
from .ontology import load_ontology
from .store import GraphStore, Hop


class QueryError(ValueError):
    """The query makes no sense for this graph. The message tells the agent how to fix it."""


@dataclass
class Row:
    cells: dict[str, Value]
    facts: list[str]
    # Fact behind each numeric cell, so that a sum counts every fact once even if rows repeat it.
    sources: dict[str, str] = field(default_factory=dict)


@dataclass
class QueryResult:
    tool: str
    args: dict[str, Any]
    rows: list[Row]
    # False when rows may be missing. Such a result proves neither a total nor an absence.
    complete: bool = True
    # Set when each row says that something does not exist: the column of the entities concerned.
    absence_of: str | None = None

    @property
    def id(self) -> str:
        return query_id(self.tool, self.args)

    def payload(self) -> dict[str, Any]:
        return {
            "result_id": self.id,
            "query": {"tool": self.tool, "args": self.args},
            "complete": self.complete,
            "absence_of": self.absence_of,
            "row_count": len(self.rows),
            "rows": [{**row.cells, "facts": row.facts} for row in self.rows],
        }


def query_id(tool: str, args: dict[str, Any]) -> str:
    """Same query, same id, in any process: the server stays stateless."""
    canonical = json.dumps([tool, args], sort_keys=True, ensure_ascii=False)
    return "Q-" + hashlib.sha256(canonical.encode()).hexdigest()[:10]


FORWARD = [
    ("Supplier", Hop("SUPPLIED")),
    ("RawLot", Hop("USED_IN")),
    ("Batch", Hop("CARRIED", forward=False)),
    ("Shipment", Hop("DELIVERED_TO")),
]
BACKWARD = [
    ("Store", Hop("DELIVERED_TO", forward=False)),
    ("Shipment", Hop("CARRIED")),
    ("Batch", Hop("USED_IN", forward=False)),
    ("RawLot", Hop("SUPPLIED", forward=False)),
]
COLUMN = {
    "Supplier": "supplier",
    "RawLot": "lot",
    "Batch": "batch",
    "Shipment": "shipment",
    "Store": "store",
}


class Toolbox:
    NAMES = (
        "search_entities",
        "get_entity",
        "list_relations",
        "find_entities",
        "lab_tests",
        "trace_forward",
        "trace_back",
        "batches_without_recall",
    )

    def __init__(self, store: GraphStore) -> None:
        self.store = store
        self.ontology = load_ontology()

    def run(self, tool: str, args: dict[str, Any]) -> QueryResult:
        if tool not in self.NAMES:
            raise QueryError(f"unknown tool {tool}")
        try:
            return getattr(self, tool)(**args)
        except TypeError as error:
            raise QueryError(f"invalid arguments for {tool}: {error}") from error

    def search_entities(self, text: str, kind: str | None = None, limit: int = 5) -> QueryResult:
        if kind is not None:
            self._class(kind)
        limit = max(1, min(limit, 20))
        args = _args(text=text, kind=kind, limit=limit)
        rows = [
            Row(
                {"key": n.key, "kind": n.kind, "label": n.label, "score": round(score, 3)},
                [f"{n.key}#name"] if "name" in n.properties else [],
            )
            for n, score in self.store.search(text, kind, limit)
        ]
        return QueryResult("search_entities", args, rows, complete=False)

    def get_entity(self, key: str) -> QueryResult:
        node = self._node(key)
        rows = [
            Row(
                {"property": f.predicate, "value": f.value},
                [f.id],
                _numeric("value", f.value, f.id),
            )
            for f in node.facts()
        ]
        return QueryResult("get_entity", {"key": key}, rows)

    def list_relations(self, key: str, predicate: str) -> QueryResult:
        node = self._node(key)
        relation = self.ontology.relations.get(predicate)
        if relation is None:
            raise QueryError(
                f"unknown relation {predicate}. Known: {_join(self.ontology.relations)}"
            )
        # Without this check, a meaningless question would come back empty and look like a proof.
        if node.kind not in (relation.source, relation.target):
            raise QueryError(
                f"{predicate} links {relation.source} to {relation.target}; {key} is a {node.kind}"
            )
        edges = [e for e in self.store.edges_of(key) if e.predicate == predicate]
        labels = self.store.nodes(sorted({k for e in edges for k in (e.source, e.target)}))
        rows = []
        for edge in edges:
            row = Row({"source": edge.source, "target": edge.target}, [edge.id])
            for column in ("source", "target"):
                label = labels[row.cells[column]].label
                if label != row.cells[column]:
                    row.cells[f"{column}_label"] = label
            _add_properties(row, edge)
            rows.append(row)
        return QueryResult("list_relations", {"key": key, "predicate": predicate}, rows)

    def find_entities(self, kind: str, where: dict[str, Value] | None = None) -> QueryResult:
        where = where or {}
        for name, value in where.items():
            self._check_filter(kind, name, value)
        rows = []
        self._class(kind)
        for node in self.store.find_nodes(kind, where):
            row = Row({"key": node.key}, [])
            _add_node(row, node)
            rows.append(row)
        return QueryResult("find_entities", _args(kind=kind, where=where or None), rows)

    def lab_tests(
        self, lot: str | None = None, analyte: str | None = None, verdict: str | None = None
    ) -> QueryResult:
        where: dict[str, Value] = _args(analyte=analyte, verdict=verdict)
        for name, value in where.items():
            self._check_filter("LabTest", name, value)
        if lot is not None:
            self._node(lot, "RawLot")
        rows = []
        for node in self.store.find_nodes("LabTest", where):
            for (edge,) in self.store.paths(node.key, [Hop("TESTED_ON")]):
                if lot is None or edge.target == lot:
                    row = Row({"test": node.key, "lot": edge.target}, [edge.id])
                    _add_node(row, node)
                    rows.append(row)
        return QueryResult("lab_tests", _args(lot=lot, analyte=analyte, verdict=verdict), rows)

    def trace_forward(self, key: str) -> QueryResult:
        return self._trace("trace_forward", key, FORWARD)

    def trace_back(self, key: str) -> QueryResult:
        return self._trace("trace_back", key, BACKWARD)

    def batches_without_recall(self, lot: str) -> QueryResult:
        self._node(lot, "RawLot")
        rows = [
            Row({"batch": edge.target, "lot": lot}, [edge.id])
            for (edge,) in self.store.paths(lot, [Hop("USED_IN")])
            if not self.store.paths(edge.target, [Hop("TARGETS", forward=False)])
        ]
        return QueryResult("batches_without_recall", {"lot": lot}, rows, absence_of="batch")

    def _trace(self, tool: str, key: str, chain: list[tuple[str, Hop]]) -> QueryResult:
        node = self._node(key)
        kinds = [kind for kind, _ in chain]
        if node.kind not in kinds:
            raise QueryError(f"{tool} starts from {_join(kinds)}; {key} is a {node.kind}")
        hops = [hop for _, hop in chain[kinds.index(node.kind) :]]
        paths = self.store.paths(key, hops)
        labels = self.store.nodes(
            sorted({k for p in paths for e in p for k in (e.source, e.target)})
        )
        rows = []
        for path in paths:
            row = Row({}, [])
            for edge in path:
                for end in (edge.source, edge.target):
                    column = COLUMN[labels[end].kind]
                    row.cells[column] = end
                    if labels[end].label != end:
                        row.cells[f"{column}_label"] = labels[end].label
                row.facts.append(edge.id)
                _add_properties(row, edge)
            rows.append(row)
        return QueryResult(tool, {"key": key}, rows)

    def _node(self, key: str, kind: str | None = None) -> Node:
        node = self.store.node(key)
        if node is None:
            raise QueryError(f"no entity has the key {key!r}. Use search_entities to find keys")
        if kind is not None and node.kind != kind:
            raise QueryError(f"{key} is a {node.kind}, expected a {kind}")
        return node

    def _class(self, kind: str):
        if kind not in self.ontology.classes:
            raise QueryError(f"unknown class {kind}. Known: {_join(self.ontology.classes)}")
        return self.ontology.classes[kind]

    def _check_filter(self, kind: str, name: str, value: Value) -> None:
        """Reject filters that can never match: their empty result would look like a proof."""
        type_name = self._class(kind).properties.get(name)
        if type_name is None:
            raise QueryError(
                f"{kind} has no property {name}. Known: {_join(self._class(kind).properties)}"
            )
        if type_name == "number":
            if not isinstance(value, (int, float)):
                raise QueryError(f"{name} must be a number")
        elif type_name == "date":
            try:
                date.fromisoformat(str(value))
            except ValueError:
                raise QueryError(f"{name} must be a YYYY-MM-DD date") from None
        else:
            known = {str(n.properties[name]) for n in self.store.find_nodes(kind, {})}
            if value not in known:
                raise QueryError(f"no {kind} has {name}={value!r}. Known: {_join(sorted(known))}")


def _args(**values: Any) -> dict[str, Any]:
    return {k: v for k, v in values.items() if v is not None}


def _join(names: Iterable[str]) -> str:
    return ", ".join(names)


def _numeric(column: str, value: Value | None, fact_id: str) -> dict[str, str]:
    return {column: fact_id} if isinstance(value, (int, float)) else {}


def _add_properties(row: Row, edge: Edge) -> None:
    for name, value in edge.properties.items():
        fact_id = f"{edge.id}#{name}"
        row.cells[name] = value
        row.facts.append(fact_id)
        row.sources |= _numeric(name, value, fact_id)


def _add_node(row: Row, node: Node) -> None:
    for fact in node.facts():
        row.cells[fact.predicate] = fact.value
        row.facts.append(fact.id)
        row.sources |= _numeric(fact.predicate, fact.value, fact.id)
