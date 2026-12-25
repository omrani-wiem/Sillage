"""Evaluation questions. Expected answers are read straight from the dataset, never from the tools,
so a bug in the tools cannot hide itself.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ..dataset import CONTAMINATED_LOT
from ..model import Graph


class Question(BaseModel):
    id: str
    category: str
    text: str
    status: Literal["answered", "insufficient_data"] = "answered"
    kind: str | None = None  # class of the entities the answer must list
    entities: list[str] = []  # exactly these
    numbers: list[float] = []  # at least these


def build_questions(graph: Graph, seed: int = 11) -> list[Question]:
    rng = random.Random(seed)
    lots = [n.key for n in graph.nodes if n.kind == "RawLot" and n.key != CONTAMINATED_LOT]
    batches = [n.key for n in graph.nodes if n.kind == "Batch"]
    tests = {n.key: n.properties for n in graph.nodes if n.kind == "LabTest"}

    def targets(source: str, predicate: str) -> set[str]:
        return {e.target for e in graph.edges if (e.source, e.predicate) == (source, predicate)}

    def sources(target: str, predicate: str) -> set[str]:
        return {e.source for e in graph.edges if (e.target, e.predicate) == (target, predicate)}

    questions: list[Question] = []

    def add(category: str, text: str, **expected) -> None:
        number = sum(q.category == category for q in questions) + 1
        questions.append(
            Question(id=f"{category}-{number}", category=category, text=text, **expected)
        )

    for lot in [CONTAMINATED_LOT, *rng.sample(lots, 5)]:
        add(
            "supplier",
            f"Which supplier delivered raw lot {lot}?",
            kind="Supplier",
            entities=sorted(sources(lot, "SUPPLIED")),
        )
    used = [lot for lot in lots if targets(lot, "USED_IN")]
    for lot in [CONTAMINATED_LOT, *rng.sample(used, 5)]:
        stores = {
            store
            for batch in targets(lot, "USED_IN")
            for shipment in sources(batch, "CARRIED")
            for store in targets(shipment, "DELIVERED_TO")
        }
        add(
            "exposure",
            f"Which stores received goods made with raw lot {lot}, and how many are there?",
            kind="Store",
            entities=sorted(stores),
            numbers=[len(stores)],
        )
    for batch in rng.sample(batches, 6):
        add(
            "origin",
            f"Which raw lots went into batch {batch}?",
            kind="RawLot",
            entities=sorted(sources(batch, "USED_IN")),
        )
    for batch in rng.sample(batches, 6):
        units = [
            e.properties["units"]
            for e in graph.edges
            if e.predicate == "CARRIED" and e.target == batch
        ]
        add(
            "total",
            f"How many units of batch {batch} were shipped in total?",
            numbers=[sum(units)],
        )
    for analyte in sorted({t["analyte"] for t in tests.values()}):
        failed = {
            lot
            for test, properties in tests.items()
            if properties["analyte"] == analyte and properties["verdict"] == "non_compliant"
            for lot in targets(test, "TESTED_ON")
        }
        add(
            "lab",
            f"Which raw lots failed a lab test for {analyte}?",
            kind="RawLot",
            entities=sorted(failed),
        )
    recalled = {e.target for e in graph.edges if e.predicate == "TARGETS"}
    for lot in [CONTAMINATED_LOT, *rng.sample(used, 3)]:
        add(
            "recall_gap",
            f"Which batches made with raw lot {lot} are not covered by any recall?",
            kind="Batch",
            entities=sorted(targets(lot, "USED_IN") - recalled),
        )
    for text in (
        "Which supplier delivered raw lot L-9042?",
        "How many units of batch B-0999 were shipped in total?",
        "Which raw lots failed a lab test for cadmium?",
        "What is the retail price of the Salmon Quiche?",
        "Who is the quality manager of Atelier Garonne?",
        "How many consumers fell ill after eating batch B-0001?",
    ):
        add("unanswerable", text, status="insufficient_data")
    return questions


def write_questions(questions: list[Question], path: Path) -> None:
    lines = [json.dumps(q.model_dump(), ensure_ascii=False) for q in questions]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def read_questions(path: Path) -> list[Question]:
    return [Question.model_validate_json(x) for x in path.read_text(encoding="utf-8").splitlines()]
