import asyncio
from pathlib import Path

import pytest

from sillage.agents import RunResult
from sillage.agents.reference import ReferenceAgent
from sillage.answer import Claim
from sillage.evals.mutations import benchmark
from sillage.evals.questions import Question, build_questions, read_questions
from sillage.evals.runner import is_correct, run, summarise
from sillage.grounding import Verifier
from sillage.mcp_server import create_server

QUESTIONS = Path(__file__).parent.parent / "evals" / "questions.jsonl"


@pytest.fixture(scope="module")
def questions():
    return read_questions(QUESTIONS)


def test_question_file_is_up_to_date(graph, questions):
    assert questions == build_questions(graph)
    held_out = read_questions(QUESTIONS.with_name("held_out.jsonl"))
    assert len(held_out) > 20 and not {q.text for q in held_out} & {q.text for q in questions}


def test_reference_agent_passes_end_to_end(store, questions):
    agent = ReferenceAgent(create_server(store), Verifier(store))
    summary = summarise(asyncio.run(run(agent, questions, store)))
    assert summary["failures"] == []
    assert summary["first_submission_hallucination_rate"] == 0


def test_verifier_benchmark(store, questions):
    report = asyncio.run(benchmark(store, questions))
    assert report["correct_claims_accepted"] == report["correct_claims"] > 0
    for name, counts in report["detectable"].items():
        assert counts["tried"] > 0 and counts["caught"] == counts["tried"], name
    for name, counts in report["blind_spots"].items():
        assert counts["tried"] > 0, name


@pytest.mark.parametrize(
    ("text", "correct"),
    [
        ("Stores ST-001 and ST-002: 2 stores.", True),
        ("Epicerie Voltaire Paris and ST-002: 2 stores.", True),
        ("Store ST-001: 2 stores.", False),
        ("Stores ST-001, ST-002 and ST-003: 2 stores.", False),
        ("Stores ST-001 and ST-002: 3 stores.", False),
    ],
)
def test_scoring_needs_the_exact_list_and_numbers(store, text, correct):
    question = Question(
        id="x-1", category="x", text="?", kind="Store", entities=["ST-001", "ST-002"], numbers=[2]
    )
    result = RunResult("?", status="answered", claims=[Claim(text=text)])
    assert is_correct(question, result, store) is correct
