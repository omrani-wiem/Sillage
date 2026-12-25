"""Loads the ontology and rejects any graph that does not respect it."""

from __future__ import annotations

import re
from datetime import date
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from .model import Graph


class ClassDef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prefix: str
    description: str
    properties: dict[str, str]


class RelationDef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str
    target: str
    properties: dict[str, str] = {}


class Ontology(BaseModel):
    model_config = ConfigDict(extra="forbid")
    classes: dict[str, ClassDef]
    relations: dict[str, RelationDef]

    def kind_of(self, key: str) -> str | None:
        """Class of an entity, read from its key ('L-0007' is a RawLot)."""
        prefix = key.rsplit("-", 1)[0]
        return next((name for name, c in self.classes.items() if c.prefix == prefix), None)

    def validate_graph(self, graph: Graph) -> list[str]:
        """Return every violation. An empty list means the graph is valid."""
        errors: list[str] = []
        kinds: dict[str, str] = {}
        for node in graph.nodes:
            if node.key in kinds:
                errors.append(f"{node.key}: duplicate key")
            kinds[node.key] = node.kind
            cls = self.classes.get(node.kind)
            if cls is None:
                errors.append(f"{node.key}: unknown class {node.kind}")
                continue
            if not re.fullmatch(rf"{cls.prefix}-\d+", node.key):
                errors.append(f"{node.key}: key must look like {cls.prefix}-<digits>")
            errors += _check_properties(node.key, node.properties, cls.properties)
        seen: set[str] = set()
        for edge in graph.edges:
            if edge.id in seen:
                errors.append(f"{edge.id}: duplicate relation")
            seen.add(edge.id)
            rel = self.relations.get(edge.predicate)
            if rel is None:
                errors.append(f"{edge.id}: unknown relation {edge.predicate}")
                continue
            for end, expected in ((edge.source, rel.source), (edge.target, rel.target)):
                actual = kinds.get(end)
                if actual is None:
                    errors.append(f"{edge.id}: {end} does not exist")
                elif actual != expected:
                    errors.append(f"{edge.id}: {end} is a {actual}, expected {expected}")
            errors += _check_properties(edge.id, edge.properties, rel.properties)
        return errors


def _check_properties(owner: str, actual: dict, declared: dict[str, str]) -> list[str]:
    errors = [f"{owner}: undeclared property {name}" for name in actual.keys() - declared.keys()]
    errors += [f"{owner}: missing property {name}" for name in declared.keys() - actual.keys()]
    for name in actual.keys() & declared.keys():
        if not _has_type(actual[name], declared[name]):
            errors.append(f"{owner}.{name}: {actual[name]!r} is not a {declared[name]}")
    return errors


def _has_type(value: object, type_name: str) -> bool:
    if type_name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if not isinstance(value, str):
        return False
    if type_name == "date":
        try:
            return date.fromisoformat(value).isoformat() == value
        except ValueError:
            return False
    return True


@lru_cache
def load_ontology() -> Ontology:
    text = (Path(__file__).parent / "ontology.yaml").read_text(encoding="utf-8")
    return Ontology.model_validate(yaml.safe_load(text))
