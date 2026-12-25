import os

import pytest

from sillage.dataset import build_graph
from sillage.store import MemoryStore


@pytest.fixture(scope="session")
def graph():
    return build_graph()


@pytest.fixture(scope="session")
def store(graph):
    memory = MemoryStore()
    memory.load(graph)
    return memory


@pytest.fixture(scope="session")
def neo4j_store(graph):
    """Loads the graph in Neo4j. Opt-in, because loading replaces the Sillage data there."""
    uri = os.environ.get("SILLAGE_TEST_NEO4J_URI")
    if not uri:
        pytest.skip("set SILLAGE_TEST_NEO4J_URI to run the Neo4j tests")
    from sillage.store.neo4j import Neo4jStore

    neo = Neo4jStore(uri, "neo4j", os.environ.get("NEO4J_PASSWORD", "sillage-local"))
    neo.load(graph)
    yield neo
    neo.close()
