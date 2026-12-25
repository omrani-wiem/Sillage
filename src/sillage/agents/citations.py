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

    def locate(self, claim: CitedClaim) -> list[str]:
        """References whose rows name the entities of a claim, to help the model fix its sources."""
        codes = set(re.findall(r"\b[A-Z]{1,4}-\d+\b", claim.text))
        found = []
        for name, payload in self._results.items():
            rows = [
                f"{name}.{i}"
                for i, row in enumerate(payload["rows"], 1)
                if codes & {v for k, v in row.items() if k != "facts" and isinstance(v, str)}
            ]
            if rows:
                found.append(rows[0] if len(rows) == 1 else name)
        return found

    def expand(self, answer: CitedAnswer) -> Answer:
        return Answer(status=answer.status, claims=[self._expand(c) for c in answer.claims])

    def _expand(self, claim: CitedClaim) -> Claim:
        evidence: list[str] = []
        derivations: list[Derivation] = []
        lists: list[str] = []
        for source in claim.sources:
            reference = source.strip().strip("[]")
            match = REFERENCE.fullmatch(reference)
            payload = self._results.get(match[1]) if match else None
            rows = payload["rows"] if payload else None
            if rows and payload["absence_of"]:
                # Each row of such a result states an absence: attach the query that proves it.
                proof = self._totals[f"{match[1]}:count({payload['absence_of']})"]
                if proof not in derivations:
                    derivations.append(proof)
            if reference in self._totals:
                if self._totals[reference] not in derivations:
                    derivations.append(self._totals[reference])
            elif rows and match[2] and 1 <= int(match[2]) <= len(rows):
                evidence += rows[int(match[2]) - 1]["facts"]
            elif rows and not match[2] and not match[3]:
                lists.append(payload["result_id"])
                # A whole result backs the names it lists and the values shared by all its rows.
                # Other values need their own row, or they could go to the wrong entity.
                shared = {c for c in rows[0] if c != "facts" and len({r[c] for r in rows}) == 1}
                evidence += [
                    fact
                    for row in rows
                    for fact in row["facts"]
                    if "#" not in fact or fact.rsplit("#", 1)[1] in shared
                ]
            else:
                evidence.append(reference)  # unknown: the verifier will reject it
        return Claim(
            text=claim.text,
            evidence=list(dict.fromkeys(evidence)),
            derivations=derivations,
            lists=lists,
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
