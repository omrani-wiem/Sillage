"""Sends real traces, through the real Langfuse SDK, to a stand-in server on this machine."""

import asyncio
import gzip
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from sillage.agents.local import LocalAgent
from sillage.grounding import Verifier
from sillage.mcp_server import create_server
from sillage.telemetry import Tracer
from test_agents import DONE, LOOKUP, ScriptedModel, final


@pytest.fixture
def langfuse(monkeypatch):
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            received.append((self.path, body))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"successes": [], "errors": []}).encode())

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LANGFUSE_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    yield received
    server.shutdown()


def test_a_run_is_traced_from_question_to_verification(store, langfuse):
    tracer = Tracer()
    model = ScriptedModel(LOOKUP, DONE, final("Lot L-0007 was tested."))
    agent = LocalAgent(model, create_server(store), Verifier(store), "m", tracer=tracer)
    result = asyncio.run(agent.ask("Was lot L-0007 tested?"))
    tracer.flush()
    assert result.status == "answered"
    traces = b"".join(body for path, body in langfuse if "traces" in path)
    for name in (b"sillage", b"model", b"lab_tests", b"grounding"):
        assert name in traces
    assert any(b"first_submission_hallucination_rate" in body for _, body in langfuse)
