"""Short references that a small local model can copy without mistakes.

The model cites `Q1.2` (a row) or `Q1:count(store)` (a total). They are expanded here into the fact
ids and derivations that the verifier checks. This step is not trusted: the verifier still looks up
every fact and recomputes every total.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..answer import Answer, Claim, Derivation

REFERENCE = re.compile(r"(Q\d+)(?:\.(\d+)|:(count|sum)\((\w+)\))?")


class CitedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, description="One short sentence")
    sources: list[str] = Field(
        description='References copied from the tool results: "Q1.2" or "Q1:count(store)"'
    )


class CitedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["answered", "insufficient_data"]
    claims: list[CitedClaim] = Field(default_factory=list)


class Citations:
    """The numbered query results of one conversation."""

    def __init__(self) -> None:
        self._results: dict[str, dict[str, Any]] = {}
        self._totals: dict[str, Derivation] = {}

    def register(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Number a tool result and return the compact version shown to the model."""
        name = f"Q{len(self._results) + 1}"
        self._results[name] = payload
        view: dict[str, Any] = {"result": name}
        if payload["complete"]:
            totals = self._compute_totals(name, payload)
            self._totals |= totals
            view["totals"] = {reference: d.value for reference, d in totals.items()}
        view["rows"] = [
            {"ref": f"{name}.{i}"} | {k: v for k, v in row.items() if k != "facts"}
            for i, row in enumerate(payload["rows"], 1)
        ]
        return view

    @staticmethod
    def _compute_totals(name: str, payload: dict[str, Any]) -> dict[str, Derivation]:
        rows = payload["rows"]

        def total(op: Literal["count", "sum"], column: str, value: float) -> Derivation:
            return Derivation(op=op, result_id=payload["result_id"], column=column, value=value)

        if not rows:
            return {f"{name}:count(rows)": total("count", "rows", 0)}
        totals = {}
        for column in rows[0]:
            # Entity columns are the only ones whose distinct values are worth counting.
            if column in ENTITY_COLUMNS:
                count = len({row[column] for row in rows})
                totals[f"{name}:count({column})"] = total("count", column, count)
            # Only quantities carried by a relation add up: a sum of limits means nothing.
            elif column in ("units", "quantity_kg") and len(rows) > 1:
                values = {
                    fact: row[column]
                    for row in rows
                    for fact in row["facts"]
                    if fact.endswith(f"#{column}")
                }
                totals[f"{name}:sum({column})"] = total("sum", column, sum(values.values()))
        return totals

    def expand(self, answer: CitedAnswer) -> Answer:
        return Answer(status=answer.status, claims=[self._expand(c) for c in answer.claims])

    def _expand(self, claim: CitedClaim) -> Claim:
        evidence: list[str] = []
        derivations: list[Derivation] = []
        for source in claim.sources:
            reference = source.strip().strip("[]")
            match = REFERENCE.fullmatch(reference)
            rows = self._results[match[1]]["rows"] if match and match[1] in self._results else None
            if reference in self._totals:
                derivations.append(self._totals[reference])
            elif rows and match[2] and 1 <= int(match[2]) <= len(rows):
                evidence += rows[int(match[2]) - 1]["facts"]
            elif rows and not match[2] and not match[3]:
                # A whole result backs the names it lists, not its numbers: those need their row,
                # otherwise a value could be attributed to the wrong entity.
                evidence += [f for row in rows for f in row["facts"] if "#" not in f]
            else:
                evidence.append(reference)  # unknown: the verifier will reject it
        return Claim(
            text=claim.text, evidence=list(dict.fromkeys(evidence)), derivations=derivations
        )


ENTITY_COLUMNS = {
    "key",
    "source",
    "target",
    "test",
    "supplier",
    "lot",
    "batch",
    "shipment",
    "store",
}
