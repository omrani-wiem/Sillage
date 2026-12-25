# Sillage

**An agent that investigates food recalls and proves every fact it states.**

A contaminated lot of salmon enters a factory. Which batches used it? Which stores received them?
Is any of those batches missing from the official recall? One invented number here means unsafe food
stays on the shelves, or safe food is destroyed.

Sillage (French for *wake*, the trail a boat leaves) answers these questions with Claude and a
knowledge graph. Claude never writes directly to the user. It submits separate **claims**, each with
its evidence, and a program checks them against the graph. Claims that are not proven are not shown.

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
    Q[Question] --> A[Claude on Bedrock]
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

## Try it

You need Python 3.11+ and [uv](https://docs.astral.sh/uv/). This part needs neither AWS nor Docker:

```bash
uv sync --all-extras
uv run pytest
uv run sillage ask --agent reference "Which supplier delivered raw lot L-0007?"
uv run sillage benchmark
```

The `reference` agent is a set of rules, with no language model. It only understands the question
templates of the evaluation set.

**With Claude**, configure AWS credentials that can call Amazon Bedrock. This costs money:

```bash
uv run sillage ask "Lot L-0007 may be contaminated. What should we withdraw, and is the recall complete?"
```

The default model is Claude Opus 5.6, which requires 30-day data retention. If it declines a
question, the request is retried on Claude Opus 4.8. Both can be changed, see
[`.env.example`](.env.example).

**With Neo4j:**

```bash
docker compose up -d --wait
export NEO4J_URI=bolt://localhost:7687      # PowerShell: $env:NEO4J_URI = "bolt://localhost:7687"
uv run sillage load
```

**From another MCP client**, run `uv run sillage serve` (stdio) or add `--http`. The HTTP server has
no authentication, so keep it on your machine.

## Evaluation

| Command | What it measures |
|---|---|
| `sillage benchmark` | The verifier: does it catch corrupted claims, and accept correct ones? |
| `sillage eval` | Claude: accuracy, hallucination rate, cost and latency on 37 questions |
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
| Reversed negation | 23 / 23 |
| Invented evidence | 29 / 29 |
| Real evidence the agent never read | 35 / 35 |
| No evidence | 35 / 35 |
| **Wrong verb** ("destroyed" for "supplied") | **0 / 18** |
| **Item missing from a list**, no count given | **0 / 12** |

Read these numbers with care. The claims come from a few templates, and the corruptions were written
together with the verifier. They show that it does what it was designed for, not how it copes with
everything Claude may write.

### Claude results

Not measured yet: this needs an AWS account. To produce them:

```bash
uv run sillage eval --limit 1 --output reports/claude_smoke.json   # 7 questions, to check the cost
uv run sillage eval --output reports/claude.json
```

## Known limits

- The verifier does not understand verbs, and does not notice an incomplete list without a count.
  These are the last two rows of the table.
- It prefers rejecting a true claim to accepting a doubtful one. How often it wrongly rejects
  Claude's own wording is unknown until the evaluation above is run.
- Costs use Anthropic list prices. Bedrock sets its own: update `PRICES` in
  [`telemetry.py`](src/sillage/telemetry.py) before quoting a figure.
- The offline search matches spelling, not meaning. `SILLAGE_EMBEDDER=titan` uses Amazon Titan.

## Deploy on Bedrock AgentCore

[`main.py`](main.py) serves the AgentCore contract (`/invocations` and `/ping` on port 8080). It has
been tested locally, **not yet deployed to AWS**. The steps below follow the
[AgentCore CLI guide](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-get-started-cli.html):

1. `npm install -g @aws/agentcore`, then create a project with `agentcore create`.
2. Copy `main.py`, `pyproject.toml`, `uv.lock`, `README.md`, `src/`, `Dockerfile` and
   `.dockerignore` to `app/sillage/` in that project.
3. Register the runtime, then deploy:

   ```bash
   agentcore add runtime --name sillage --language python \
     --build-config '{"build":"ContainerLocal","dockerfile":"app/sillage/Dockerfile"}'
   agentcore deploy
   agentcore invoke --runtime sillage --payload '{"prompt":"Which supplier delivered raw lot L-0007?"}'
   ```

Without `NEO4J_URI`, the container serves the synthetic dataset from memory.

## Layout

```text
src/sillage/ontology.yaml    classes and relations
src/sillage/dataset.py       synthetic data, with one planted incident
src/sillage/store/           Neo4j, and an in-memory equivalent
src/sillage/tools.py         replayable queries, exposed by mcp_server.py
src/sillage/grounding.py     the verifier
src/sillage/agents/          Claude, the rule-based reference, and the gate they share
src/sillage/evals/           questions, scoring and corruption benchmark
main.py                      AgentCore entrypoint
```
