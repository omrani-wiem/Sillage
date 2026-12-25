"""Measures the verifier: corrupt correct claims in known ways and count how many it catches.

The last two corruptions are expected to go through. They document what the verifier cannot see.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..agents.reference import ReferenceAgent
from ..answer import Claim
from ..grounding import CODE, DATE, Ledger, Verifier
from ..mcp_server import create_server
from ..store import GraphStore
from ..tools import Toolbox
from .questions import Question


@dataclass
class Context:
    rng: random.Random
    store: GraphStore
    ledger: Ledger


Mutation = Callable[[Claim, Context], Claim | None]


def _edit(claim: Claim, **changes: Any) -> Claim:
    return claim.model_copy(update=changes, deep=True)


def invented_entity(claim: Claim, _: Context) -> Claim | None:
    return _replace_code(claim, lambda code: f"{code.rsplit('-', 1)[0]}-9{code[-3:]}")


def swapped_entity(claim: Claim, context: Context) -> Claim | None:
    def other(code: str) -> str:
        kind = context.store.node(code).kind
        named = set(CODE.findall(claim.text))
        keys = [n.key for n in context.store.find_nodes(kind, {}) if n.key not in named]
        return context.rng.choice(keys)

    return _replace_code(claim, other)


def _replace_code(claim: Claim, replace: Callable[[str], str]) -> Claim | None:
    codes = CODE.findall(claim.text)
    return _edit(claim, text=claim.text.replace(codes[-1], replace(codes[-1]))) if codes else None


def _numbers(text: str) -> list[re.Match[str]]:
    masked = DATE.sub(lambda m: " " * len(m[0]), CODE.sub(lambda m: " " * len(m[0]), text))
    return list(re.finditer(r"\d+", masked))


def changed_number(claim: Claim, context: Context) -> Claim | None:
    found = _numbers(claim.text)
    if not found:
        return None
    match = context.rng.choice(found)
    wrong = str(int(match[0]) + context.rng.randint(1, 9))
    return _edit(claim, text=claim.text[: match.start()] + wrong + claim.text[match.end() :])


def consistent_wrong_total(claim: Claim, _: Context) -> Claim | None:
    """The sentence and its derivation agree with each other, but not with the graph."""
    if not claim.derivations or claim.derivations[0].value == 0:
        return None
    right = claim.derivations[0]
    wrong = right.model_copy(update={"value": right.value + 1})
    text = re.sub(rf"\b{right.value:.0f}\b", f"{wrong.value:.0f}", claim.text, count=1)
    return _edit(claim, text=text, derivations=[wrong])


def changed_date(claim: Claim, _: Context) -> Claim | None:
    dates = DATE.findall(claim.text)
    if not dates:
        return None
    return _edit(claim, text=claim.text.replace(dates[0], f"2025{dates[0][4:]}"))


def reversed_verdict(claim: Claim, _: Context) -> Claim | None:
    if "non-compliant" not in claim.text:
        return None
    return _edit(claim, text=claim.text.replace("non-compliant", "compliant"))


def reversed_negation(claim: Claim, _: Context) -> Claim | None:
    if claim.text.startswith("No recall"):
        return _edit(claim, text=claim.text.replace("No recall", "Recall R-001", 1))
    text = re.sub(r"\b(is|was|were)\b", r"\1 not", claim.text, count=1)
    return _edit(claim, text=text) if text != claim.text else None


def false_failure(claim: Claim, context: Context) -> Claim | None:
    """A lot that passed is said to have failed, citing its real, compliant test."""
    if "non-compliant" not in claim.text:
        return None
    passed = Toolbox(context.store).lab_tests(verdict="compliant")
    context.ledger.record(passed.payload())
    row = context.rng.choice(passed.rows)
    text = f"Raw lot {row.cells['lot']} failed a lab test for {row.cells['analyte']}."
    return _edit(claim, text=text, evidence=row.facts)


def borrowed_absence(claim: Claim, context: Context) -> Claim | None:
    """The proof is about one batch, the sentence about another one, which does have a recall."""
    if not claim.text.startswith("No recall"):
        return None
    batch, lot = CODE.findall(claim.text)
    for edge in context.store.edges_of(lot):
        if edge.predicate == "USED_IN" and any(
            other.predicate == "TARGETS" for other in context.store.edges_of(edge.target)
        ):
            return _edit(claim, text=claim.text.replace(batch, edge.target), evidence=[edge.id])
    return None


def invented_evidence(claim: Claim, _: Context) -> Claim | None:
    if not claim.evidence:
        return None
    return _edit(claim, evidence=[*claim.evidence[:-1], claim.evidence[-1] + "_estimated"])


def guessed_evidence(claim: Claim, context: Context) -> Claim | None:
    """The cited fact is real, but no tool returned it: the agent cannot have read it."""
    unread = [
        fact.id
        for node in context.store.find_nodes("Batch", {})
        for fact in node.facts()
        if fact.id not in context.ledger.facts
    ]
    return _edit(claim, evidence=[*claim.evidence, context.rng.choice(unread)])


def no_evidence(claim: Claim, _: Context) -> Claim | None:
    return _edit(claim, evidence=[], derivations=[])


def wrong_verb(claim: Claim, _: Context) -> Claim | None:
    for right, wrong in (("supplied", "destroyed"), ("reached", "left"), ("shipped", "discarded")):
        if f" {right}" in claim.text:
            return _edit(claim, text=claim.text.replace(right, wrong))
    return None


def shortened_list(claim: Claim, _: Context) -> Claim | None:
    """One item is dropped from a list, and the sentence no longer states the count."""
    if claim.text.count(", ") < 1 or ": " not in claim.text or not claim.derivations:
        return None
    head, items = claim.text.rstrip(".").split(": ")
    kept = items.split(", ")[:-1]
    head = re.sub(r"\b\d+ (stores|raw lots)$", r"these \1", head)
    return _edit(claim, text=f"{head}: {', '.join(kept)}.", evidence=claim.evidence[:-1])


DETECTABLE: list[Mutation] = [
    invented_entity,
    swapped_entity,
    changed_number,
    consistent_wrong_total,
    changed_date,
    reversed_verdict,
    false_failure,
    reversed_negation,
    borrowed_absence,
    invented_evidence,
    guessed_evidence,
    no_evidence,
]
BLIND_SPOTS: list[Mutation] = [wrong_verb, shortened_list]


async def benchmark(store: GraphStore, questions: list[Question], seed: int = 3) -> dict[str, Any]:
    verifier = Verifier(store)
    agent = ReferenceAgent(create_server(store), verifier)
    rng = random.Random(seed)
    correct = accepted = 0
    totals = {m.__name__: [0, 0] for m in [*DETECTABLE, *BLIND_SPOTS]}
    for question in questions:
        result = await agent.ask(question.text)
        context = Context(rng, store, agent.last_ledger)
        correct += result.first_claims
        accepted += len(result.claims)
        for claim in result.claims:
            for mutation in [*DETECTABLE, *BLIND_SPOTS]:
                corrupted = mutation(claim, context)
                if corrupted is not None:
                    totals[mutation.__name__][0] += 1
                    totals[mutation.__name__][1] += bool(verifier.check(corrupted, context.ledger))

    def table(mutations: list[Mutation]) -> dict[str, dict[str, int]]:
        return {
            m.__name__: dict(zip(("tried", "caught"), totals[m.__name__], strict=True))
            for m in mutations
        }

    return {
        "correct_claims": correct,
        "correct_claims_accepted": accepted,
        "detectable": table(DETECTABLE),
        "blind_spots": table(BLIND_SPOTS),
    }
