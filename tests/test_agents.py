import asyncio
from types import SimpleNamespace

import pytest
from anthropic.types.beta import BetaMessage

from sillage.agents.claude import ClaudeAgent
from sillage.grounding import Reason, Verifier
from sillage.mcp_server import create_server
from sillage.telemetry import Usage

EVIDENCE = "T-0009>TESTED_ON>L-0007"


class ScriptedClient:
    """Stands in for Bedrock: replays prepared turns and keeps the requests it received."""

    def __init__(self, *turns):
        self.turns = list(turns)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    async def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        stop_reason, content = turn
        return BetaMessage.model_validate(
            {
                "id": "msg",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-6",
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "content": content,
                "usage": {"input_tokens": 1000, "output_tokens": 100},
            }
        )


def call(name, **arguments):
    return {"type": "tool_use", "id": f"call-{name}", "name": name, "input": arguments}


def submit(text, evidence=(EVIDENCE,), status="answered"):
    claims = [{"text": text, "evidence": list(evidence)}] if text else []
    return "tool_use", [call("submit_answer", status=status, claims=claims)]


LOOKUP = ("tool_use", [call("lab_tests", lot="L-0007", verdict="non_compliant")])


@pytest.fixture
def ask(store):
    def run(*turns, **options):
        client = ScriptedClient(*turns)
        agent = ClaudeAgent(
            client, create_server(store), Verifier(store), "claude-opus-5-6", **options
        )
        return asyncio.run(agent.ask("Was lot L-0007 tested?")), client

    return run


def test_proven_answer_goes_through(ask):
    result, client = ask(LOOKUP, submit("Lot L-0007 was tested."))
    assert result.status == "answered" and len(result.claims) == 1
    assert result.model_calls == 2 and result.submissions == 1
    assert result.usage.cost_usd == pytest.approx(2 * (1000 * 4 + 100 * 20) / 1e6)
    assert client.requests[1]["messages"][-1]["content"][0]["is_error"] is False


def test_rejected_claim_returns_to_the_model_and_can_be_repaired(ask):
    result, client = ask(LOOKUP, submit("Lot L-0008 was tested."), submit("Lot L-0007 was tested."))
    feedback = client.requests[2]["messages"][-1]["content"][0]
    assert feedback["is_error"] and "L-0008" in feedback["content"]
    assert [c.text for c in result.claims] == ["Lot L-0007 was tested."]
    assert result.first_rejections[0].violations[0].reason == Reason.UNSUPPORTED_ENTITY
    # The history only ever grows.
    before, after = client.requests[1]["messages"], client.requests[2]["messages"]
    assert after[: len(before)] == before


def test_claims_that_stay_unproven_are_withheld(ask):
    result, _ = ask(LOOKUP, *[submit("Lot L-0008 was tested.")] * 3)
    assert result.claims == [] and len(result.withheld) == 1
    assert result.status == "insufficient_data"


def test_evidence_the_model_never_read_is_rejected(ask):
    result, _ = ask(submit("Lot L-0007 was tested."), LOOKUP, submit("Lot L-0007 was tested."))
    assert result.first_rejections[0].violations[0].reason == Reason.NOT_RETRIEVED
    assert result.status == "answered"


def test_tool_errors_and_invalid_answers_are_reported_to_the_model(ask):
    result, client = ask(
        ("tool_use", [call("get_entity", key="L-9999")]),
        ("tool_use", [call("submit_answer", status="maybe")]),
        submit("", status="answered"),
        submit("", status="insufficient_data"),
    )
    contents = [r["messages"][-1]["content"][0] for r in client.requests[1:]]
    assert all(c["is_error"] for c in contents)
    assert "no entity has the key" in contents[0]["content"]
    assert result.status == "insufficient_data"


def test_text_without_submission_is_never_shown(ask):
    prose = ("end_turn", [{"type": "text", "text": "Everything is fine."}])
    result, client = ask(prose, prose)
    assert result.status == "failed" and result.claims == []
    assert "submit_answer" in client.requests[1]["messages"][-1]["content"]


@pytest.mark.parametrize(("stop", "status"), [("refusal", "refused"), ("max_tokens", "failed")])
def test_interrupted_turns_run_no_tool(ask, stop, status):
    result, _ = ask((stop, LOOKUP[1]))
    assert result.status == status and result.tool_calls == []


def test_a_failed_model_call_is_reported_without_leaking_details(ask):
    result, _ = ask(RuntimeError("account 123456789012"))
    assert result.status == "failed"
    assert "RuntimeError" in result.detail and "1234" not in result.detail


def test_the_number_of_model_calls_is_bounded(ask):
    result, client = ask(*[LOOKUP] * 5, max_model_calls=3)
    assert result.status == "failed" and len(client.requests) == 3


def test_unknown_model_has_an_unknown_cost():
    usage = Usage()
    tokens = SimpleNamespace(
        input_tokens=1,
        output_tokens=1,
        cache_read_input_tokens=None,
        cache_creation_input_tokens=None,
    )
    usage.add("some-other-model", tokens)
    assert usage.cost_usd is None and usage.input_tokens == 1
