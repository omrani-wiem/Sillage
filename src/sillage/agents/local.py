"""An open-weight model running on this machine with Ollama, using the graph through MCP.

Small models often write their answer as text instead of calling a tool. So the work is split in two
phases: free tool calls while the model explores, then a final answer constrained by a JSON schema.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import httpx
from mcp import Client
from ollama import ResponseError
from pydantic import ValidationError

from ..grounding import Verifier
from ..telemetry import Tracer
from .base import Gate, Rejection, RunResult
from .citations import Citations, CitedAnswer

log = logging.getLogger(__name__)

SYSTEM = """\
You investigate food-safety incidents with a traceability knowledge graph.

How goods flow: Supplier -SUPPLIED-> RawLot -USED_IN-> Batch <-CARRIED- Shipment -DELIVERED_TO-> \
Store. LabTest -TESTED_ON-> RawLot. Recall -TARGETS-> Batch. Batch -OF_PRODUCT-> Product.

Key prefixes: SUP- supplier, L- raw lot, B- batch, S- shipment, ST- store, T- lab test, R- recall.

First, query the graph with the tools. Call only the one or two tools the question needs. Use \
only the tools, never your own knowledge. Which tool to use:
- one direct relation of an entity (who supplied a lot, which recall targets a batch, which \
batches a lot went into, which shipments carried a batch): list_relations
- everything downstream, up to the stores: trace_forward
- everything upstream, down to the suppliers: trace_back
- laboratory results: lab_tests. For failed tests, always pass verdict="non_compliant"
- which batches made with a lot no recall covers: batches_without_recall

When you have the data, reply DONE.\
"""

ANSWER = """\
Now write the final answer to this question: {question}

Rules:
- One short sentence per claim, in the language of the question.
- `sources` holds references copied from the tool results: "Q1.2" for a row, "Q1" for all the rows \
of a result, "Q1:count(store)" for a total. Each claim needs at least one.
- Name entities by their key, such as L-0007. Copy keys, names, dates and numbers exactly.
- Never count or add yourself. Use a number from `totals`, and cite it.
- When the question asks which ones, name every item by its key in one claim, and cite the whole \
result, such as "Q1". A count alone is not an answer.
- When the question asks how many, also state the total as a number, in its own claim.
- To say that something does not exist, cite a total equal to 0.
- If the tools did not return the answer, or returned an error for the entity in the question, set \
status to insufficient_data and leave claims empty.\
"""

# Small models sometimes repeat themselves without end. A normal answer is far below this.
MAX_REPLY_TOKENS = 700
MAX_QUERIES = 12
TOO_LONG = "Your reply was cut because it was too long. Write a much shorter answer."

NO_QUERY = "You have not queried the graph yet. Call a tool now."


class LocalAgent:
    def __init__(
        self,
        client: Any,
        mcp_target: Any,
        verifier: Verifier,
        model: str,
        context_tokens: int = 8192,
        tracer: Tracer | None = None,
        max_model_calls: int = 14,
    ) -> None:
        self._client = client
        self._mcp_target = mcp_target  # an MCPServer object, or the URL of a remote server
        self._verifier = verifier
        self._model = model
        self._context_tokens = context_tokens
        self._tracer = tracer or Tracer()
        self._max_model_calls = max_model_calls

    async def ask(self, question: str) -> RunResult:
        result = RunResult(question)
        started = time.perf_counter()
        with self._tracer.span("sillage", "agent", input=question) as span:
            async with Client(self._mcp_target) as mcp:
                try:
                    await self._run(question, mcp, result)
                except (ResponseError, ConnectionError, httpx.HTTPError) as error:
                    log.error("call to %s failed: %s", self._model, error)
                    result.detail = (
                        "the local model is unavailable: is Ollama running, and the model pulled?"
                    )
            result.latency_s = time.perf_counter() - started
            span.update(output={"status": result.status, "claims": [c.text for c in result.claims]})
            if result.first_claims:
                rejected = len(result.first_rejections) / result.first_claims
                self._tracer.score("first_submission_hallucination_rate", rejected)
        return result

    async def _run(self, question: str, mcp: Client, result: RunResult) -> None:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
        ]
        gate = Gate(self._verifier, result)
        citations = Citations()
        await self._explore(messages, mcp, gate, citations, result)
        messages.append({"role": "user", "content": ANSWER.format(question=question)})
        schema = CitedAnswer.model_json_schema()
        while result.model_calls < self._max_model_calls:
            message, cut = await self._call_model(messages, result, format=schema)
            if cut:  # leave the runaway text out of the conversation
                messages.append({"role": "user", "content": TOO_LONG})
                continue
            messages.append({"role": "assistant", "content": message.content})
            feedback = self._submit(message.content or "", gate, citations)
            if feedback is None:
                return
            messages.append({"role": "user", "content": feedback})
        result.detail = f"no accepted answer after {self._max_model_calls} model calls"

    async def _explore(
        self,
        messages: list[dict[str, Any]],
        mcp: Client,
        gate: Gate,
        citations: Citations,
        result: RunResult,
    ) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            }
            for t in (await mcp.list_tools()).tools
        ]
        seen: set[str] = set()
        reminded = False
        # Keep a few calls for the answer and its corrections.
        while result.model_calls < self._max_model_calls - 4:
            message, _ = await self._call_model(messages, result, tools=tools)
            messages.append(message.model_dump(exclude_none=True))
            if not message.tool_calls:
                if result.tool_calls or reminded:
                    return
                reminded = True
                messages.append({"role": "user", "content": NO_QUERY})
                continue
            repeated = True
            for call in message.tool_calls:
                name, arguments = call.function.name, dict(call.function.arguments)
                signature = json.dumps([name, arguments], sort_keys=True)
                # Small models can repeat the same query many times: do not fill the context.
                content = "Already returned above."
                if signature not in seen and len(result.tool_calls) < MAX_QUERIES:
                    repeated = False
                    seen.add(signature)
                    content = await self._query(name, arguments, mcp, gate, citations, result)
                messages.append({"role": "tool", "tool_name": name, "content": content})
            if repeated:
                return

    async def _call_model(
        self, messages: list[dict[str, Any]], result: RunResult, **options: Any
    ) -> tuple[Any, bool]:
        """Return the reply, and whether it was cut for being too long."""
        with self._tracer.span("model", "generation", model=self._model) as span:
            response = await self._client.chat(
                model=self._model,
                messages=messages,
                options={
                    "temperature": 0,
                    "seed": 0,
                    "num_ctx": self._context_tokens,
                    "num_predict": MAX_REPLY_TOKENS,
                },
                **options,
            )
            tokens = {"input": response.prompt_eval_count or 0, "output": response.eval_count or 0}
            span.update(usage_details=tokens)
        result.model_calls += 1
        result.usage.add(tokens["input"], tokens["output"])
        if tokens["input"] + tokens["output"] >= self._context_tokens:
            log.warning("the context is full: raise SILLAGE_CONTEXT_TOKENS")
        return response.message, response.done_reason == "length"

    async def _query(
        self,
        name: str,
        arguments: dict[str, Any],
        mcp: Client,
        gate: Gate,
        citations: Citations,
        result: RunResult,
    ) -> str:
        with self._tracer.span(name, "tool", input=arguments) as span:
            answer = await mcp.call_tool(name, arguments)
            result.tool_calls.append({"tool": name, "args": arguments})
            if answer.is_error:
                text = "\n".join(c.text for c in answer.content if c.type == "text")
                span.update(level="WARNING", status_message=text)
                return f"ERROR: {text}"
            payload = answer.structured_content
            span.update(output=payload)
            if "result_id" in payload:
                gate.ledger.record(payload)
                payload = citations.register(payload)
            return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    def _submit(self, content: str, gate: Gate, citations: Citations) -> str | None:
        """Return the feedback for the model, or None when the answer is final."""
        try:
            cited = CitedAnswer.model_validate_json(content)
        except ValidationError as error:
            return f"Invalid answer: {error}"
        if cited.status == "answered" and not cited.claims:
            return "An answered question needs at least one claim."
        with self._tracer.span("grounding", "guardrail", input=cited.model_dump()) as span:
            rejected = gate.submit(citations.expand(cited))
            span.update(output={"rejected": [r.claim.text for r in rejected]})
        if not rejected:
            return None
        sources = {c.text: citations.locate(c) for c in cited.claims}
        return _feedback(rejected, sources)


def _feedback(rejected: list[Rejection], sources: dict[str, list[str]]) -> str:
    lines = [
        "Some claims are not proven. Often only `sources` is wrong. Correct them, then write the "
        "whole answer again, including the claims that were right."
    ]
    for rejection in rejected:
        lines.append(f"- {rejection.claim.text}")
        lines += [f"    {v.reason}: {v.detail}" for v in rejection.violations]
        if sources.get(rejection.claim.text):
            lines.append(f"    Look at: {', '.join(sources[rejection.claim.text])}")
    return "\n".join(lines)
