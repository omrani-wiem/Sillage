"""Claude on Amazon Bedrock, using the graph through MCP.

The loop is written by hand rather than with the SDK tool runner because the answer goes through the
gate: a rejected submission returns to Claude as a tool error, an accepted one ends the run.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from anthropic import (
    AnthropicError,
    AsyncAnthropicBedrock,
    BetaFallbackState,
    BetaRefusalFallbackMiddleware,
)
from mcp import Client
from pydantic import ValidationError

from ..answer import Answer
from ..config import Settings
from ..grounding import Verifier
from ..telemetry import Tracer
from .base import Gate, Rejection, RunResult

SUBMIT = "submit_answer"
log = logging.getLogger(__name__)

SYSTEM = """\
You investigate food-safety incidents for a quality team, using a traceability knowledge graph. \
Your answers can trigger the withdrawal of products, so the team acts only on what is proven.

Query the graph with the tools, then call submit_answer. Text written outside submit_answer is not \
shown to anyone. A program checks each claim against the graph and returns the ones it rejects, \
with the reason.

How to write claims:
- One short sentence per claim, in the language of the question.
- Everything named in the sentence must appear in its evidence: entity keys, names, dates and \
numbers. Cite the fact ids found in the `facts` lists of the tool results, exactly as written.
- Name entities by key, adding the name when there is one: "ST-004 (Epicerie Voltaire Lille)".
- Write dates as YYYY-MM-DD and numbers as digits.
- For a total, use a derivation on the result_id of a query. The total is recomputed.
- To state that something does not exist, use a derivation whose count is 0 on a query that \
returned no row. Any sentence containing a negation needs one.
- When the question asks for a list, give the complete list and state its count.

Answer what was asked, without extra findings. If the graph does not hold the answer, or an entity \
in the question does not exist, submit the status insufficient_data with no claim. Do not fill \
gaps from general knowledge.\
"""

SUBMIT_TOOL = {
    "name": SUBMIT,
    "description": "Submit the final answer for verification. Call it once the queries are done.",
    "input_schema": Answer.model_json_schema(),
}


def create_client(settings: Settings) -> AsyncAnthropicBedrock:
    # Questions about pathogens can trip safety classifiers. A declined request is then retried on
    # the fallback model.
    fallback = BetaRefusalFallbackMiddleware([{"model": settings.fallback_model}])
    return AsyncAnthropicBedrock(aws_region=settings.aws_region, middleware=[fallback])


class ClaudeAgent:
    def __init__(
        self,
        client: Any,
        mcp_target: Any,
        verifier: Verifier,
        model: str,
        effort: str = "medium",
        tracer: Tracer | None = None,
        max_model_calls: int = 14,
    ) -> None:
        self._client = client
        self._mcp_target = mcp_target  # an MCPServer object, or the URL of a remote server
        self._verifier = verifier
        self._model = model
        self._effort = effort
        self._tracer = tracer or Tracer()
        self._max_model_calls = max_model_calls

    async def ask(self, question: str) -> RunResult:
        result = RunResult(question)
        started = time.perf_counter()
        with self._tracer.span("sillage", "agent", input=question) as span:
            async with Client(self._mcp_target) as mcp:
                with BetaFallbackState():
                    await self._loop(question, mcp, result)
            result.latency_s = time.perf_counter() - started
            span.update(output={"status": result.status, "claims": [c.text for c in result.claims]})
            if result.first_claims:
                rejected = len(result.first_rejections) / result.first_claims
                self._tracer.score("first_submission_hallucination_rate", rejected)
        return result

    async def _loop(self, question: str, mcp: Client, result: RunResult) -> None:
        gate = Gate(self._verifier, result)
        tools = [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in (await mcp.list_tools()).tools
        ] + [SUBMIT_TOOL]
        # Append-only: editing earlier messages would break prompt caching and thinking blocks.
        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        reminded = False
        while result.model_calls < self._max_model_calls:
            try:
                response = await self._call_model(messages, tools, result)
            except (AnthropicError, RuntimeError) as error:  # RuntimeError: no AWS credentials
                # The message can name AWS accounts: it goes to the log, not to the caller.
                log.error("call to %s failed: %s", self._model, error)
                result.detail = f"the call to the model failed ({type(error).__name__})"
                return
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason == "refusal":
                result.status, result.detail = "refused", "the model declined the request"
                return
            if response.stop_reason == "end_turn" and not reminded:
                reminded = True
                messages.append({"role": "user", "content": f"Give your answer with {SUBMIT}."})
                continue
            if response.stop_reason != "tool_use":
                # A truncated or refused turn can hold half-written tool calls: run none of them.
                result.detail = f"the model stopped early ({response.stop_reason})"
                return
            calls = [block for block in response.content if block.type == "tool_use"]
            queries = [c for c in calls if c.name != SUBMIT]
            outputs = dict(
                zip(
                    [c.id for c in queries],
                    await asyncio.gather(*(self._query(c, mcp, gate, result) for c in queries)),
                    strict=True,
                )
            )
            for call in calls:
                if call.name == SUBMIT:
                    feedback = self._submit(call.input, gate)
                    if feedback is None:
                        return
                    outputs[call.id] = (feedback, True)
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": call.id,
                            "content": outputs[call.id][0],
                            "is_error": outputs[call.id][1],
                        }
                        for call in calls
                    ],
                }
            )
        result.detail = f"no accepted answer after {self._max_model_calls} model calls"

    async def _call_model(self, messages: list, tools: list, result: RunResult) -> Any:
        with self._tracer.span("claude", "generation", model=self._model) as span:
            response = await self._client.beta.messages.create(
                model=self._model,
                max_tokens=16000,
                system=SYSTEM,
                tools=tools,
                messages=messages,
                thinking={"type": "adaptive"},
                output_config={"effort": self._effort},
                cache_control={"type": "ephemeral"},
            )
            span.update(
                usage_details={
                    "input": response.usage.input_tokens,
                    "output": response.usage.output_tokens,
                    "cache_read_input_tokens": response.usage.cache_read_input_tokens or 0,
                    "cache_creation_input_tokens": response.usage.cache_creation_input_tokens or 0,
                }
            )
        result.model_calls += 1
        result.usage.add(response.model, response.usage)
        return response

    async def _query(
        self, call: Any, mcp: Client, gate: Gate, result: RunResult
    ) -> tuple[str, bool]:
        with self._tracer.span(call.name, "tool", input=call.input) as span:
            answer = await mcp.call_tool(call.name, call.input)
            result.tool_calls.append({"tool": call.name, "args": call.input})
            if answer.is_error:
                text = "\n".join(c.text for c in answer.content if c.type == "text")
                span.update(level="WARNING", status_message=text)
                return text, True
            payload = answer.structured_content
            gate.ledger.record(payload)
            text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            span.update(output=payload)
            return text, False

    def _submit(self, arguments: Any, gate: Gate) -> str | None:
        """Return the feedback for Claude, or None when the answer is final."""
        try:
            answer = Answer.model_validate(arguments)
        except ValidationError as error:
            return f"Invalid answer: {error}"
        if answer.status == "answered" and not answer.claims:
            return "An answered question needs at least one claim."
        with self._tracer.span("grounding", "guardrail", input=arguments) as span:
            rejected = gate.submit(answer)
            span.update(output={"rejected": [r.claim.text for r in rejected]})
        return _feedback(rejected) if rejected else None


def _feedback(rejected: list[Rejection]) -> str:
    lines = [
        "Some claims are not proven. Correct or drop them, then submit the whole answer again."
    ]
    for rejection in rejected:
        lines.append(f"- {rejection.claim.text}")
        lines += [f"    {v.reason}: {v.detail}" for v in rejection.violations]
    return "\n".join(lines)
