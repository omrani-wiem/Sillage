"""What every agent shares: the result format and the gate in front of the user."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from ..answer import Answer, Claim
from ..grounding import Ledger, Verifier, Violation
from ..telemetry import Usage

Status = Literal["answered", "insufficient_data", "failed"]


@dataclass
class Rejection:
    claim: Claim
    violations: list[Violation]


@dataclass
class RunResult:
    question: str
    status: Status = "failed"
    claims: list[Claim] = field(default_factory=list)  # proven, safe to show
    withheld: list[Rejection] = field(default_factory=list)  # still unproven at the end
    # First submission only, before any repair: this is what measures the agent itself.
    first_claims: int = 0
    first_rejections: list[Rejection] = field(default_factory=list)
    submissions: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    model_calls: int = 0
    usage: Usage = field(default_factory=Usage)
    latency_s: float = 0.0
    detail: str = ""


class Agent(Protocol):
    async def ask(self, question: str) -> RunResult: ...


class Gate:
    """Only proven claims go through. The agent may correct a rejected answer a few times."""

    def __init__(self, verifier: Verifier, result: RunResult, max_repairs: int = 2) -> None:
        self.ledger = Ledger()
        self._verifier = verifier
        self._result = result
        self._max_repairs = max_repairs
        self._proven: list[Claim] = []
        self._rejected: list[Rejection] = []

    def submit(self, answer: Answer) -> list[Rejection]:
        """Return the claims to correct. An empty list means the answer is final."""
        result = self._result
        checked = [Rejection(c, self._verifier.check(c, self.ledger)) for c in answer.claims]
        rejected = [r for r in checked if r.violations]
        result.submissions += 1
        if result.submissions == 1:
            result.first_claims = len(checked)
            result.first_rejections = rejected
        proven = [r.claim for r in checked if not r.violations]
        if not answer.claims and self._proven:
            # The model gave up after a rejection: keep what it had already proven.
            result.claims, result.withheld, result.status = self._proven, self._rejected, "answered"
            return []
        self._proven, self._rejected = proven, rejected
        if rejected and result.submissions <= self._max_repairs:
            return rejected
        result.claims = proven
        result.withheld = rejected
        # An answer left with no proven claim is not an answer.
        result.status = answer.status if result.claims else "insufficient_data"
        return []
