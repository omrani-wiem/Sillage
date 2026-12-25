"""Command line: sillage ask | eval | benchmark | questions | load | serve | api."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .config import Settings, open_store
from .dataset import build_graph
from .evals.questions import build_questions, read_questions, write_questions
from .ontology import load_ontology
from .telemetry import Tracer

QUESTIONS = Path("evals/questions.jsonl")  # used to improve the agent
HELD_OUT = Path("evals/held_out.jsonl")  # same templates, other entities: only for final scores
HELD_OUT_SEED = 2027


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sillage")
    commands = parser.add_subparsers(dest="command", required=True)

    def with_agent(name: str, help_text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--agent", choices=["local", "reference"], default="local")
        return command

    ask = with_agent("ask", "answer one question")
    ask.add_argument("question")
    evaluate = with_agent("eval", "run the evaluation questions")
    evaluate.add_argument("--limit", type=int, help="only the first N questions of each category")
    evaluate.add_argument("--held-out", action="store_true", help="use the held-out questions")
    evaluate.add_argument("--output", type=Path, help="write the report to this file")
    bench = commands.add_parser("benchmark", help="measure the verifier on corrupted claims")
    bench.add_argument("--output", type=Path)
    commands.add_parser("questions", help="regenerate the evaluation questions")
    commands.add_parser("load", help="load the dataset in Neo4j, replacing the Sillage graph")
    serve = commands.add_parser("serve", help="run the MCP server")
    serve.add_argument("--http", action="store_true", help="streamable HTTP instead of stdio")
    serve.add_argument("--port", type=int, default=8000)
    api = with_agent("api", "run the web interface and HTTP API")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", type=int, default=8080)

    options = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return globals()[f"_{options.command}"](options, Settings.from_env())


def _ask(options: argparse.Namespace, settings: Settings) -> int:
    from .service import create_agent

    tracer = Tracer()
    agent = create_agent(options.agent, settings, open_store(settings), tracer)
    result = asyncio.run(agent.ask(options.question))
    tracer.flush()
    if result.status == "failed":
        print(f"No answer: {result.detail}")
    elif not result.claims:
        print("No proven answer found in the graph.")
    elif result.status == "insufficient_data":
        print("Partial answer. This is what could be proven:")
    for claim in result.claims:
        print(f"• {claim.text}")
        for fact in claim.evidence:
            print(f"    fact   {fact}")
        for d in claim.derivations:
            print(f"    check  {d.op}({d.column}) of {d.result_id} = {d.value:g}")
    if result.withheld:
        print(f"{len(result.withheld)} unproven claim(s) withheld.")
    tokens = result.usage.input_tokens + result.usage.output_tokens
    print(f"\n{result.latency_s:.1f} s, {tokens} tokens, {len(result.tool_calls)} graph queries")
    return 0 if result.status in ("answered", "insufficient_data") else 1


def _eval(options: argparse.Namespace, settings: Settings) -> int:
    from .evals.runner import run, summarise
    from .service import create_agent

    questions = read_questions(HELD_OUT if options.held_out else QUESTIONS)
    if options.limit:
        questions = [q for q in questions if int(q.id.rsplit("-", 1)[1]) <= options.limit]
    store, tracer = open_store(settings), Tracer()
    agent = create_agent(options.agent, settings, store, tracer)
    scored = asyncio.run(run(agent, questions, store))
    tracer.flush()
    model = settings.model if options.agent == "local" else None
    _report({"agent": options.agent, "model": model, **summarise(scored)}, options.output)
    return 0


def _benchmark(options: argparse.Namespace, settings: Settings) -> int:
    from .evals.mutations import benchmark

    report = asyncio.run(benchmark(open_store(settings), read_questions(QUESTIONS)))
    _report(report, options.output)
    return 0


def _report(report: dict, output: Path | None) -> None:
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8", newline="\n")


def _questions(options: argparse.Namespace, settings: Settings) -> int:
    graph = build_graph()
    QUESTIONS.parent.mkdir(exist_ok=True)
    questions = build_questions(graph)
    write_questions(questions, QUESTIONS)
    known = {q.text for q in questions}
    held_out = [q for q in build_questions(graph, HELD_OUT_SEED) if q.text not in known]
    write_questions(held_out, HELD_OUT)
    print(f"{len(questions)} questions in {QUESTIONS}, {len(held_out)} in {HELD_OUT}")
    return 0


def _load(options: argparse.Namespace, settings: Settings) -> int:
    if not settings.neo4j_uri:
        print("Set NEO4J_URI first.", file=sys.stderr)
        return 1
    graph = build_graph()
    errors = load_ontology().validate_graph(graph)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    open_store(settings).load(graph)
    print(f"{len(graph.nodes)} nodes and {len(graph.edges)} relations loaded")
    return 0


def _serve(options: argparse.Namespace, settings: Settings) -> int:
    from .mcp_server import create_server

    server = create_server(open_store(settings))
    if options.http:
        server.run("streamable-http", port=options.port)
    else:
        server.run("stdio")
    return 0


def _api(options: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from .api import create_api
    from .service import create_agent

    store, tracer = open_store(settings), Tracer()
    agent = create_agent(options.agent, settings, store, tracer)
    print(f"Open http://localhost:{options.port}")
    uvicorn.run(create_api(agent, store, tracer), host=options.host, port=options.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
