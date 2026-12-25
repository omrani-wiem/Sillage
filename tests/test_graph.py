from collections import Counter

import pytest

from sillage.dataset import CONTAMINATED_LOT, build_graph
from sillage.model import Edge, Graph, Node
from sillage.ontology import load_ontology
from sillage.store import Hop
from sillage.store.base import get_fact

TRACE = [Hop("USED_IN"), Hop("CARRIED", False), Hop("DELIVERED_TO")]


def test_dataset_respects_ontology_and_is_deterministic(graph):
    assert load_ontology().validate_graph(graph) == []
    assert build_graph() == graph


def test_planted_incident(graph):
    used = {
        e.target for e in graph.edges if e.source == CONTAMINATED_LOT and e.predicate == "USED_IN"
    }
    recalled = {e.target for e in graph.edges if e.source == "R-001"}
    assert len(used) == 5 and len(recalled) == 3 and recalled < used
    ingredients = Counter(e.target for e in graph.edges if e.predicate == "OF_INGREDIENT")
    assert set(ingredients.values()) == {6}


@pytest.mark.parametrize(
    ("graph", "message"),
    [
        (Graph([Node("X-1", "Alien")]), "unknown class"),
        (Graph([Node("ING-1", "Ingredient", {"name": "a"})]), "missing property allergen"),
        (Graph([Node("ING-1", "Ingredient", {"name": 3, "allergen": "b"})]), "is not a string"),
        (Graph([], [Edge("L-1", "USED_IN", "B-1", {"quantity_kg": 1})]), "does not exist"),
        (Graph([], [Edge("L-1", "EATS", "B-1")]), "unknown relation"),
        (
            Graph([Node("R-1", "Recall", {"opened_on": "02/04/2026", "reason": "x"})]),
            "is not a date",
        ),
    ],
)
def test_ontology_rejects_invalid_graphs(graph, message):
    assert any(message in error for error in load_ontology().validate_graph(graph))


def test_every_fact_id_resolves_to_itself(graph, store):
    for item in [*graph.nodes, *graph.edges]:
        for fact in item.facts():
            assert get_fact(store, fact.id) == fact


@pytest.mark.parametrize(
    "bad", ["", "L-0007", "L-9999#received_on", "a>b", "L-0007#nope", ">>", "#"]
)
def test_unknown_fact_ids_resolve_to_nothing(store, bad):
    assert get_fact(store, bad) is None


def test_search_finds_misspelled_names(store):
    assert store.search("smoked salmn", "Ingredient", 1)[0][0].label == "smoked salmon"


@pytest.mark.neo4j
def test_neo4j_matches_memory(graph, store, neo4j_store):
    assert neo4j_store.all_nodes() == store.all_nodes()
    for key in (CONTAMINATED_LOT, "B-0001", "ST-001", "L-9999"):
        assert neo4j_store.node(key) == store.node(key)
        assert neo4j_store.edges_of(key) == store.edges_of(key)
        assert neo4j_store.paths(key, TRACE) == store.paths(key, TRACE)
    where = {"verdict": "non_compliant"}
    assert neo4j_store.find_nodes("LabTest", where) == store.find_nodes("LabTest", where)
    for edge in graph.edges[:20]:
        for fact in edge.facts():
            assert get_fact(neo4j_store, fact.id) == fact
    for query in ("smoked salmn", "Zitouna"):
        ours, theirs = store.search(query, None, 1)[0], neo4j_store.search(query, None, 1)[0]
        assert ours[0] == theirs[0] and abs(ours[1] - theirs[1]) < 1e-3
