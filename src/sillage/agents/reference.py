"""Rule-based agent, with no language model. It answers only the evaluation question templates.

It exists to run the whole pipeline (MCP, ledger, gate, metrics) offline and in CI, and to supply
the correct claims that the mutation benchmark corrupts. Its scores say nothing about a real model.
"""

from __future__ import annotations

import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

from mcp import Client

from ..answer import Answer, Claim, Derivation
from ..grounding import Ledger, Verifier
from .base import Gate, RunResult


class _Unanswerable(Exception):
    pass


Query = Callable[..., Awaitable[dict[str, Any]]]


class ReferenceAgent:
    def __init__(self, mcp_target: Any, verifier: Verifier) -> None:
        self._mcp_target = mcp_target
        self._verifier = verifier
        self.last_ledger = Ledger()

    async def ask(self, question: str) -> RunResult:
        result = RunResult(question)
        gate = Gate(self._verifier, result, max_repairs=0)
        self.last_ledger = gate.ledger
        started = time.perf_counter()
        async with Client(self._mcp_target) as mcp:

            async def query(tool: str, **args: Any) -> dict[str, Any]:
                result.tool_calls.append({"tool": tool, "args": args})
                answer = await mcp.call_tool(tool, args)
                if answer.is_error:
                    raise _Unanswerable
                gate.ledger.record(answer.structured_content)
                return answer.structured_content

            try:
                answer = Answer(status="answered", claims=await _route(question, query))
            except _Unanswerable:
                answer = Answer(status="insufficient_data")
        gate.submit(answer)
        result.latency_s = time.perf_counter() - started
        return result


async def _route(question: str, query: Query) -> list[Claim]:
    for pattern, handler in ROUTES:
        match = re.fullmatch(pattern, question)
        if match:
            return await handler(query, *match.groups())
    raise _Unanswerable


def _count(result: dict[str, Any], column: str, value: int) -> Derivation:
    return Derivation(op="count", result_id=result["result_id"], column=column, value=value)


def _list_claim(
    result: dict[str, Any], column: str, text: str, relation: str
) -> tuple[Claim, list[str]]:
    """A claim naming every distinct value of a column, with its count."""
    evidence: dict[str, str] = {}
    for row in result["rows"]:
        evidence.setdefault(
            row[column], next(f for f in row["facts"] if relation in f and "#" not in f)
        )
    keys = sorted(evidence)
    claim = Claim(
        text=text.format(count=len(keys), items=", ".join(keys)),
        evidence=[evidence[k] for k in keys],
        derivations=[_count(result, column, len(keys))],
    )
    return claim, keys


async def _supplier(query: Query, lot: str) -> list[Claim]:
    row = (await query("list_relations", key=lot, predicate="SUPPLIED"))["rows"][0]
    return [
        Claim(
            text=f"{row['source']} ({row['source_label']}) supplied raw lot {lot}.",
            evidence=row["facts"],
        )
    ]


async def _stores(query: Query, lot: str) -> list[Claim]:
    trace = await query("trace_forward", key=lot)
    text = f"Goods made with raw lot {lot} reached {{count}} stores: {{items}}."
    return [_list_claim(trace, "store", text, ">DELIVERED_TO>")[0]]


async def _lots(query: Query, batch: str) -> list[Claim]:
    trace = await query("trace_back", key=batch)
    text = f"Batch {batch} was made from {{count}} raw lots: {{items}}."
    return [_list_claim(trace, "lot", text, ">USED_IN>")[0]]


async def _units(query: Query, batch: str) -> list[Claim]:
    trace = await query("list_relations", key=batch, predicate="CARRIED")
    total = sum(row["units"] for row in trace["rows"])
    derivation = Derivation(op="sum", result_id=trace["result_id"], column="units", value=total)
    return [Claim(text=f"{total} units of batch {batch} were shipped.", derivations=[derivation])]


async def _failed(query: Query, analyte: str) -> list[Claim]:
    tests = await query("lab_tests", analyte=analyte, verdict="non_compliant")
    return [
        Claim(
            text=(
                f"Raw lot {row['lot']} is non-compliant for {analyte}: {row['value']} "
                f"{row['unit']} on {row['sampled_on']}, for a limit of {row['limit']}."
            ),
            evidence=row["facts"],
        )
        for row in tests["rows"]
    ]


async def _uncovered(query: Query, lot: str) -> list[Claim]:
    claims = []
    used = await query("list_relations", key=lot, predicate="USED_IN")
    for row in used["rows"]:
        recalls = await query("list_relations", key=row["target"], predicate="TARGETS")
        if recalls["row_count"] == 0:
            claims.append(
                Claim(
                    text=f"No recall targets batch {row['target']}, made with raw lot {lot}.",
                    evidence=[row["facts"][0]],
                    derivations=[_count(recalls, "source", 0)],
                )
            )
    return claims


ROUTES: list[tuple[str, Callable[..., Awaitable[list[Claim]]]]] = [
    (r"Which supplier delivered raw lot (\S+)\?", _supplier),
    (r"Which stores received goods made with raw lot (\S+), and how many are there\?", _stores),
    (r"Which raw lots went into batch (\S+)\?", _lots),
    (r"How many units of batch (\S+) were shipped in total\?", _units),
    (r"Which raw lots failed a lab test for (.+)\?", _failed),
    (r"Which batches made with raw lot (\S+) are not covered by any recall\?", _uncovered),
]
