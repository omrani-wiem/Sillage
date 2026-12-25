import asyncio

import pytest
from mcp import Client

from sillage.dataset import CONTAMINATED_LOT
from sillage.mcp_server import create_server
from sillage.tools import QueryError, Toolbox


@pytest.fixture(scope="module")
def toolbox(store):
    return Toolbox(store)


def test_trace_forward_matches_a_direct_walk_of_the_dataset(graph, toolbox):
    def targets(source, predicate):
        return {e.target for e in graph.edges if e.source == source and e.predicate == predicate}

    expected = set()
    for batch in targets(CONTAMINATED_LOT, "USED_IN"):
        for edge in graph.edges:
            if edge.predicate == "CARRIED" and edge.target == batch:
                expected |= {(batch, edge.source, s) for s in targets(edge.source, "DELIVERED_TO")}
    rows = toolbox.trace_forward(CONTAMINATED_LOT).rows
    assert {(r.cells["batch"], r.cells["shipment"], r.cells["store"]) for r in rows} == expected


def test_query_ids_are_stable(toolbox):
    assert toolbox.get_entity("L-0007").id == Toolbox(toolbox.store).get_entity("L-0007").id
    assert toolbox.get_entity("L-0007").id != toolbox.get_entity("L-0008").id


@pytest.mark.parametrize(
    ("tool", "args", "message"),
    [
        ("get_entity", {"key": "L-9999"}, "no entity"),
        ("list_relations", {"key": "SUP-01", "predicate": "TARGETS"}, "links Recall to Batch"),
        ("list_relations", {"key": "B-0001", "predicate": "EATS"}, "unknown relation"),
        ("lab_tests", {"analyte": "Listeria"}, "Listeria monocytogenes"),
        ("find_entities", {"kind": "Store", "where": {"country": "France"}}, "no property"),
        ("trace_back", {"key": "R-001"}, "starts from"),
        ("get_entity", {"nope": 1}, "invalid arguments"),
        ("load", {}, "unknown tool"),
    ],
)
def test_meaningless_queries_fail_instead_of_returning_nothing(toolbox, tool, args, message):
    with pytest.raises(QueryError, match=message):
        toolbox.run(tool, args)


def test_mcp_server_returns_the_same_data(store, toolbox):
    async def scenario():
        async with Client(create_server(store)) as client:
            names = {tool.name for tool in (await client.list_tools()).tools}
            good = await client.call_tool("trace_forward", {"key": CONTAMINATED_LOT})
            bad = await client.call_tool("get_entity", {"key": "L-9999"})
            return names, good, bad

    names, good, bad = asyncio.run(scenario())
    assert names == {*Toolbox.NAMES, "describe_ontology"}
    assert good.structured_content == toolbox.trace_forward(CONTAMINATED_LOT).payload()
    assert bad.is_error and "no entity has the key" in bad.content[0].text
