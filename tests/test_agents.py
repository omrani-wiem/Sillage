import asyncio
import json

import httpx
import pytest
from ollama import ChatResponse

from sillage.agents.citations import Citations, CitedAnswer
from sillage.agents.local import LocalAgent
from sillage.grounding import Ledger, Reason, Verifier
from sillage.mcp_server import create_server
from sillage.telemetry import Tracer
from sillage.tools import Toolbox


class ScriptedModel:
    """Stands in for Ollama: replays prepared messages and keeps the requests it received."""

    def __init__(self, *turns):
        self.turns = list(turns)
        self.requests = []

    async def chat(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return ChatResponse(
            model="m",
            message={"role": "assistant", "content": turn["content"]}
            | {"tool_calls": turn.get("tool_calls")},
            done_reason=turn.get("done_reason", "stop"),
            prompt_eval_count=1000,
            eval_count=100,
        )


def call(name, **arguments):
    return {"content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def final(text=None, sources=("Q1.1",), status="answered"):
    claims = [{"text": text, "sources": list(sources)}] if text else []
    return {"content": json.dumps({"status": status, "claims": claims})}


LOOKUP = call("lab_tests", lot="L-0007", verdict="non_compliant")
DONE = {"content": "DONE"}


@pytest.fixture
def ask(store):
    def run(*turns, **options):
        model = ScriptedModel(*turns)
        agent = LocalAgent(model, create_server(store), Verifier(store), "m", **options)
        return asyncio.run(agent.ask("Was lot L-0007 tested?")), model

    return run


def last(request):
    return request["messages"][-1]["content"]


def test_proven_answer_goes_through(ask):
    result, model = ask(LOOKUP, DONE, final("Lot L-0007 was tested."))
    assert result.status == "answered" and len(result.claims) == 1
    assert "T-0009>TESTED_ON>L-0007" in result.claims[0].evidence
    assert (result.model_calls, result.submissions) == (3, 1)
    assert (result.usage.input_tokens, result.usage.output_tokens) == (3000, 300)
    assert "format" in model.requests[-1] and "tools" not in model.requests[-1]


def test_rejected_claim_returns_to_the_model_and_can_be_repaired(ask):
    result, model = ask(
        LOOKUP, DONE, final("Lot L-0008 was tested."), final("Lot L-0007 was tested.")
    )
    assert "L-0008" in last(model.requests[3])
    assert [c.text for c in result.claims] == ["Lot L-0007 was tested."]
    assert result.first_rejections[0].violations[0].reason == Reason.UNSUPPORTED_ENTITY


def test_claims_that_stay_unproven_are_withheld(ask):
    result, _ = ask(LOOKUP, DONE, *[final("Lot L-0008 was tested.")] * 3)
    assert result.claims == [] and len(result.withheld) == 1
    assert result.status == "insufficient_data"


def test_invalid_answers_are_reported_to_the_model(ask):
    result, model = ask(
        call("get_entity", key="L-9999"),
        DONE,
        {"content": '{"status": "maybe"}'},
        final(),
        final(status="insufficient_data"),
    )
    assert "no entity has the key" in last(model.requests[1])
    assert "Invalid answer" in last(model.requests[3])
    assert "at least one claim" in last(model.requests[4])
    assert result.status == "insufficient_data"


def test_a_model_that_skips_the_graph_is_reminded_and_proves_nothing(ask):
    result, model = ask(DONE, DONE, *[final("Lot L-0007 was tested.")] * 3)
    assert "Call a tool" in last(model.requests[1])
    assert result.first_rejections and result.claims == []


def test_a_repeated_query_ends_the_exploration(ask):
    result, _ = ask(LOOKUP, LOOKUP, final("Lot L-0007 was tested."))
    assert len(result.tool_calls) == 1 and result.status == "answered"


def test_the_number_of_model_calls_is_bounded(ask):
    queries = [call("get_entity", key=f"L-000{i}") for i in range(1, 9)]
    result, model = ask(*queries[:2], *[{"content": "nonsense"}] * 9, max_model_calls=6)
    assert result.status == "failed" and len(model.requests) == 6


def test_a_runaway_reply_is_cut_and_retried(ask):
    runaway = {"content": "blah " * 700, "done_reason": "length"}
    result, model = ask(LOOKUP, DONE, runaway, final("Lot L-0007 was tested."))
    assert model.requests[0]["options"]["num_predict"] > 0
    assert "too long" in last(model.requests[3]) and "blah" not in str(model.requests[3])
    assert result.status == "answered"


@pytest.mark.parametrize("error", [ConnectionError("refused"), httpx.ReadTimeout("slow")])
def test_a_missing_ollama_is_explained(ask, error):
    result, _ = ask(error)
    assert result.status == "failed" and "Ollama" in result.detail


@pytest.fixture
def citations(store):
    box = Toolbox(store)
    book = Citations()
    trace, empty = box.trace_forward("L-0007"), box.list_relations("B-0009", "TARGETS")
    views = [book.register(r.payload()) for r in (trace, empty, box.search_entities("salmon"))]
    return book, trace, views


def expand(book, *sources):
    cited = CitedAnswer.model_validate(
        {"status": "answered", "claims": [{"text": "x", "sources": sources}]}
    )
    return book.expand(cited).claims[0]


def test_totals_are_computed_for_the_model(citations):
    book, trace, (view, empty, search) = citations
    stores = {row.cells["store"] for row in trace.rows}
    assert view["totals"]["Q1:count(store)"] == len(stores)
    assert empty["totals"] == {"Q2:count(rows)": 0}
    assert "totals" not in search  # approximate results prove no total
    assert expand(book, "Q1:count(store)").derivations[0].result_id == trace.id


def test_references_expand_to_facts(citations):
    book, trace, _ = citations
    assert expand(book, "Q1.2").evidence == trace.rows[1].facts
    # A whole result backs names, not quantities, which could be attributed to the wrong entity.
    whole = expand(book, "Q1").evidence
    assert whole and not any("#" in fact for fact in whole)


@pytest.mark.parametrize("source", ["Q1.99", "Q1.0", "Q9", "Q1:count(nope)", "L-0007", ""])
def test_unknown_references_are_kept_so_that_the_verifier_rejects_them(citations, source):
    assert expand(citations[0], source).evidence == [source]


def test_langfuse_must_be_self_hosted(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "x")
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="your own Langfuse server"):
        Tracer()


def test_tool_results_shown_to_the_model_have_no_fact_ids(citations):
    assert all("facts" not in row for view in citations[2] for row in view["rows"])


def test_an_absence_result_proves_the_negation_it_lists(store):
    book = Citations()
    result = Toolbox(store).batches_without_recall("L-0007")
    book.register(result.payload())
    claim = expand(book, "Q1.1", "Q1:count(batch)")
    assert claim.evidence == result.rows[0].facts and len(claim.derivations) == 1


def test_a_whole_result_also_backs_the_values_shared_by_all_rows(store):
    book = Citations()
    failed = Toolbox(store).lab_tests(verdict="non_compliant")
    book.register(failed.payload())
    evidence = expand(book, "Q1").evidence
    assert sum(f.endswith("#verdict") for f in evidence) == len(failed.rows) > 1
    assert not any(f.endswith("#value") for f in evidence)


def test_feedback_says_where_the_proof_is(ask):
    _, model = ask(
        LOOKUP, DONE, final("Lot L-0007 was tested.", ["Q1.9"]), final("Lot L-0007 was tested.")
    )
    assert "Look at: Q1.1" in last(model.requests[3])


def test_proven_claims_survive_when_the_model_gives_up(ask):
    claims = [
        {"text": "Lot L-0007 was tested.", "sources": ["Q1.1"]},
        {"text": "Lot L-0008 was tested.", "sources": ["Q1.1"]},
    ]
    mixed = {"content": json.dumps({"status": "answered", "claims": claims})}
    result, _ = ask(LOOKUP, DONE, mixed, final(status="insufficient_data"))
    assert result.status == "answered" and len(result.withheld) == 1
    assert [c.text for c in result.claims] == ["Lot L-0007 was tested."]


def test_a_list_that_forgets_an_entity_is_rejected(store):
    """The model once announced ten stores and named nine."""
    trace = Toolbox(store).trace_forward("L-0007")
    book, ledger, verifier = Citations(), Ledger(), Verifier(store)
    book.register(trace.payload())
    ledger.record(trace.payload())
    stores = sorted({row.cells["store"] for row in trace.rows})

    def check(names):
        text = f"Goods made with L-0007 reached {', '.join(names)}."
        cited = CitedAnswer.model_validate(
            {"status": "answered", "claims": [{"text": text, "sources": ["Q1"]}]}
        )
        return verifier.check(book.expand(cited).claims[0], ledger)

    assert check(stores) == []
    assert check([store.node(stores[0]).label, *stores[1:]]) == []
    (violation,) = check([s for s in stores if s != "ST-004"])
    assert violation.reason == Reason.INCOMPLETE_LIST and "ST-004" in violation.detail
