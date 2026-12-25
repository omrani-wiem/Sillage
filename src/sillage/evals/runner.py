"""Runs an agent on the questions and summarises correctness, grounding, cost and latency."""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from dataclasses import dataclass
from statistics import median, quantiles
from typing import Any

from ..agents import Agent, RunResult
from ..grounding import numbers_in, plain_text
from ..store import GraphStore
from .questions import Question


@dataclass
class Scored:
    question: Question
    result: RunResult
    correct: bool


def is_correct(question: Question, result: RunResult, store: GraphStore) -> bool:
    if result.status != question.status:
        return False
    if question.status == "insufficient_data":
        return True
    text = " ".join(claim.text for claim in result.claims)
    if question.kind is not None:
        nodes = store.find_nodes(question.kind, {})
        named = {n.key for n in nodes if _mentions(text, n.key) or _mentions(text, n.label)}
        if named - _keys_in(question.text) != set(question.entities):
            return False
    without_keys = re.sub(r"\b[A-Z]{1,4}-\d+\b", " ", text)
    return set(question.numbers) <= numbers_in(without_keys)


def _mentions(text: str, name: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(plain_text(name))}(?!\w)", plain_text(text)) is not None


def _keys_in(text: str) -> set[str]:
    return set(re.findall(r"\b[A-Z]{1,4}-\d+\b", text))


async def run(
    agent: Agent, questions: list[Question], store: GraphStore, concurrency: int = 1
) -> list[Scored]:
    slots = asyncio.Semaphore(concurrency)

    async def one(question: Question) -> Scored:
        async with slots:
            result = await agent.ask(question.text)
        return Scored(question, result, is_correct(question, result, store))

    return list(await asyncio.gather(*(one(q) for q in questions)))


def summarise(scored: list[Scored]) -> dict[str, Any]:
    results = [s.result for s in scored]
    claims = sum(r.first_claims for r in results)
    rejected = sum(len(r.first_rejections) for r in results)
    reasons = Counter(
        v.reason.value for r in results for x in r.first_rejections for v in x.violations
    )
    latencies = [r.latency_s for r in results]
    costs = [r.usage.cost_usd for r in results]
    categories: dict[str, list[bool]] = {}
    for s in scored:
        categories.setdefault(s.question.category, []).append(s.correct)
    return {
        "questions": len(scored),
        "correct": sum(s.correct for s in scored),
        "accuracy": sum(s.correct for s in scored) / len(scored),
        "accuracy_by_category": {c: sum(v) / len(v) for c, v in categories.items()},
        # Share of claims the verifier rejected before any repair.
        "first_submission_hallucination_rate": rejected / claims if claims else 0.0,
        "first_submission_rejections": dict(reasons),
        "claims_withheld_after_repairs": sum(len(r.withheld) for r in results),
        "statuses": dict(Counter(r.status for r in results)),
        "latency_p50_s": median(latencies),
        "latency_p95_s": quantiles(latencies, n=20)[-1] if len(latencies) > 1 else latencies[0],
        "cost_per_answer_usd": None if None in costs else sum(costs) / len(costs),
        "tool_calls_per_answer": sum(len(r.tool_calls) for r in results) / len(results),
        "failures": [
            {"id": s.question.id, "status": s.result.status, "detail": s.result.detail}
            for s in scored
            if not s.correct
        ],
    }
