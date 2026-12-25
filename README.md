# Sillage

**An agent that investigates food recalls and proves every fact it states.**

A contaminated lot of salmon enters a factory. Which batches used it? Which stores received them?
Is any of those batches missing from the official recall? One invented number here means unsafe food
stays on the shelves, or safe food is destroyed.

Sillage (French for *wake*, the trail a boat leaves) answers these questions with a language model
and a knowledge graph. The model never writes directly to the user. It submits separate **claims**,
each with its evidence, and a program checks them against the graph. Claims that are not proven are
not shown.

**Everything is free and runs on your own machine.** No account, no API key, and no data leaves it.

| Role | Tool | License |
|---|---|---|
| Language model | Qwen 2.5 7B, with Ollama | Apache 2.0, MIT |
| Graph and vector search | Neo4j Community | GPLv3 |
| Embeddings (optional) | nomic-embed-text, with Ollama | Apache 2.0 |
| Tools for the agent | Model Context Protocol (MCP) | MIT |
| Tracing (optional) | Langfuse, self-hosted | MIT |

```text
$ sillage ask --agent reference "Which batches made with raw lot L-0007 are not covered by any recall?"
• No recall targets batch B-0009, made with raw lot L-0007.
    fact   L-0007>USED_IN>B-0009
    check  count(source) of Q-966c695b89 = 0
• No recall targets batch B-0013, made with raw lot L-0007.
    fact   L-0007>USED_IN>B-0013
    check  count(source) of Q-eb06714bb7 = 0
```

All data is synthetic: the companies, stores and incidents are invented.

## How it works

```mermaid
flowchart LR
    Q[Question] --> A[Local model with Ollama]
    A <-->|MCP| T[Read-only tools]
    T <--> G[(Neo4j)]
    A -->|claims + evidence| V{Verifier}
    G --> V
    V -->|rejected, with reasons| A
    V -->|proven| U[Answer]
```

1. **Ontology.** [`ontology.yaml`](src/sillage/ontology.yaml) declares 10 classes and 9 relations.
   A graph that breaks it is not loaded.
2. **Facts have addresses.** `L-0007>USED_IN>B-0009#quantity_kg` can be cited, then looked up again.
3. **Queries can be replayed.** A result's id is a hash of its query. To check "12 stores", the
   verifier runs the query again and counts.
4. **Absence needs proof.** "No recall covers B-0009" is accepted only if a complete query returned
   nothing. Meaningless queries fail instead of returning nothing, so a typo proves nothing.
5. **The verifier is plain code** ([`grounding.py`](src/sillage/grounding.py)). It checks that each
   code, name, date, number and negation in a sentence is backed by its evidence, and that the agent
   really read that evidence. No model judges another model.
6. **Made for small models.** They copy long ids badly and cannot count. So the model cites short
   references (`Q1.2` for a row, `Q1:count(store)` for a total computed for it), which
   [`citations.py`](src/sillage/agents/citations.py) expands into facts for the verifier.

## Try it

You need Python 3.11+, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com):

```bash
uv sync --all-extras
ollama pull qwen2.5:7b          # 4.7 GB, once
uv run sillage ask "Which stores received goods made with raw lot L-0007?"
```

Without Ollama, `--agent reference` answers with fixed rules and no language model. It only
understands the question templates of the evaluation set:

```bash
uv run pytest
uv run sillage ask --agent reference "Which supplier delivered raw lot L-0007?"
```

Settings are listed in [`.env.example`](.env.example).

**With Neo4j:**

```bash
docker compose up -d --wait
export NEO4J_URI=bolt://localhost:7687      # PowerShell: $env:NEO4J_URI = "bolt://localhost:7687"
uv run sillage load
```

**As an HTTP API**, with Neo4j, in Docker (Ollama stays on the host, to use the GPU):

```bash
docker compose --profile app up -d --build
curl localhost:8080/ask -H "content-type: application/json" \
  -d '{"question": "Which supplier delivered raw lot L-0007?"}'
```

**From another MCP client**, run `uv run sillage serve` (stdio) or add `--http`. Neither
HTTP server has authentication, so keep them on your machine.

## Evaluation

| Command | What it measures |
|---|---|
| `sillage benchmark` | The verifier: does it catch corrupted claims, and accept correct ones? |
| `sillage eval` | The model: accuracy, hallucination rate, tokens and latency on 37 questions |
| `sillage eval --held-out` | The same, on 22 questions never used to improve the agent |
| `sillage eval --agent reference` | Only that the pipeline works. The rules score 100% by design |

The *hallucination rate* is the share of claims rejected in the first submission, before any
correction. Expected answers are computed from the raw dataset, not with the agent's tools.

### Verifier results

From [`reports/verifier_benchmark.json`](reports/verifier_benchmark.json). Correct claims accepted:
35 of 35.

| Corruption | Caught |
|---|---|
| Invented entity | 35 / 35 |
| Entity swapped for another real one | 35 / 35 |
| Changed number | 21 / 21 |
| Wrong total, consistent with its derivation | 18 / 18 |
| Changed date | 3 / 3 |
| Reversed verdict | 3 / 3 |
| Failed test claimed for a lot that passed | 3 / 3 |
| Reversed negation | 23 / 23 |
| Proof of absence borrowed from another batch | 2 / 2 |
| Invented evidence | 29 / 29 |
| Real evidence the agent never read | 35 / 35 |
| No evidence | 35 / 35 |
| **Wrong verb** ("destroyed" for "supplied") | **0 / 18** |
| **Item missing from a list**, no count given | **0 / 12** |

Read these numbers with care. The claims come from a few templates, and the corruptions were written
together with the verifier. They show that it does what it was designed for, not how it copes with
everything a model may write.

### Model results

Qwen 2.5 7B on a laptop with an RTX 2050 (4 GB). One run of each set.

| | Development questions | Held-out questions |
|---|---|---|
| Correct answers | **36 / 37** | **22 / 22** |
| Claims rejected at the first attempt | 18% | 7% |
| Median time per answer | 13.8 s | 12.9 s |
| 95th percentile | 77 s | 100 s |
| Tokens per answer (in / out) | 4,088 / 184 | 3,543 / 181 |
| Money per answer | 0 | 0 |

The one failure was an "I don't know" about data that the graph holds. No false answer was shown.

- The agent was improved on the development questions: the first full run scored 31 / 37. **The
  held-out questions were never used for that.** They ask about other lots and batches, but follow
  the same templates, and include no lab-test or unanswerable question.
- That first run showed two false claims as proven, such as "L-0043 failed a lab test for
  Salmonella" about a lot that had passed. The verifier now checks test verdicts lot by lot.
- **Freely worded questions are less reliable.** Of four tried by hand, two were answered well, one
  was answered in part, and one got no answer although the graph holds it ("Which products were made
  at Atelier Loire?").
- Two runs can differ slightly, even at temperature 0.

Reports: [`local_model.json`](reports/local_model.json) and
[`local_model_held_out.json`](reports/local_model_held_out.json).

## Known limits

- The verifier does not understand verbs, except those about test results, and does not notice an incomplete list without a count.
  These are the last two rows of the table.
- It prefers rejecting a true claim to accepting a doubtful one.
- The default search matches spelling, not meaning. For meaning, run `ollama pull nomic-embed-text`
  and set `SILLAGE_EMBEDDER=ollama`.

## Layout

```text
src/sillage/ontology.yaml    classes and relations
src/sillage/dataset.py       synthetic data, with one planted incident
src/sillage/store/           Neo4j, and an in-memory equivalent
src/sillage/tools.py         replayable queries, exposed by mcp_server.py
src/sillage/grounding.py     the verifier
src/sillage/agents/          the local model, the rule-based reference, and the gate they share
src/sillage/evals/           questions, scoring and corruption benchmark
src/sillage/api.py           HTTP API
```
