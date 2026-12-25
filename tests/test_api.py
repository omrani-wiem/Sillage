import pytest
from starlette.testclient import TestClient

from sillage.agents.reference import ReferenceAgent
from sillage.api import create_api
from sillage.grounding import Verifier
from sillage.mcp_server import create_server
from sillage.telemetry import Tracer


@pytest.fixture(scope="module")
def client(store):
    agent = ReferenceAgent(create_server(store), Verifier(store))
    return TestClient(create_api(agent, Tracer()))


def test_answers_carry_their_evidence(client):
    response = client.post("/ask", json={"question": "Which supplier delivered raw lot L-0007?"})
    body = response.json()
    assert response.status_code == 200 and body["status"] == "answered"
    assert body["claims"][0]["evidence"] == ["SUP-07>SUPPLIED>L-0007"]


@pytest.mark.parametrize(
    ("content", "status"),
    [("{", 400), ("[]", 400), ('{"question": " "}', 400), (f'{{"question": "{"a" * 2001}"}}', 413)],
)
def test_bad_requests_are_refused(client, content, status):
    assert client.post("/ask", content=content).status_code == status


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}
