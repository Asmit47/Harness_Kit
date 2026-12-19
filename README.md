# Harness Kit

Four agent workflows for Python 3.11+ built on LangGraph. Bring a LangChain chat
model or a typed callable and register the tools your application already uses.

| Harness | Use it to | Inputs |
|---|---|---|
| [Research](docs/capabilities/research.md) | Answer questions with checked citations and surface disagreements | Question and read-only search |
| [Personal AI](docs/capabilities/personal.md) | Use relevant personal context, look up information, and propose approved actions | Message, caller identity, optional memory and tools |
| [Extraction](docs/capabilities/extraction.md) | Convert document text into validated fields with source offsets | Text and a Pydantic schema |
| [Review](docs/capabilities/review.md) | Find defects and improve an artifact against a rubric | Artifact, criteria, optional validators |

## Install and run

Run these commands from a checkout.

```sh
python -m pip install .
python -m examples.harvie_like
python -m examples.extract_and_review
```

The examples run offline and require no credentials.

## Quick start

Both `run` and `arun` return typed results. Use `arun` inside an existing event
loop. Each harness is also importable directly from its own submodule.

```python
from pydantic import BaseModel
from harness_kit import (
    ExtractionHarness,
    PersonalHarness,
    ResearchHarness,
    ReviewHarness,
    SearchHit,
)

# Supply a LangChain chat model or a function accepting ModelRequest.
model = existing_model


def search(query: str) -> list[SearchHit]:
    return existing_read_only_search(query)


research = ResearchHarness(model, search).run("When does the studio open?")
print(research.answer, research.sources)

assistant = PersonalHarness(model, memory=existing_memory, read_tools=read_tools)
turn = assistant.run("What is on my calendar?", user_id="u1", session_id="s1")
print(turn.answer)


class Invoice(BaseModel):
    amount: int


extraction = ExtractionHarness(model).run(text="Amount: 42", schema=Invoice)
print(extraction.data, extraction.evidence)

review = ReviewHarness(model).run(
    artifact="The meeting is Tuesday.",
    criteria=["State a meeting time or ask for clarification."],
    revise=False,
)
print(review.findings)
```

A callable model receives `ModelRequest(stage, instructions, data, output_schema)`.
It can return a JSON-shaped dict or a `ModelReply` with provider token counts. The
LangChain adapter attempts native structured output and supports a JSON fallback
when the model class lacks a structured-output implementation. Providers are
installed by the host application. An existing LangGraph node can call
`await harness.arun(...)` and return the fields its own graph needs.

## Execution and evaluation

All results include a run ID, status, metrics, warnings, and sanitized error codes.
Inspect status before relying on output. The run configurations control call limits,
deadlines, retries, context size and workflow-specific stopping conditions.
Of note, a timed-out synchronous callback may keep running in its worker thread.
Use cancellation-aware async callbacks whenever possible.

For the Personal AI harness, keep user authentication and permission checks in
the host. Write tools are proposed first. Resume with a matching explicit caller
approval after displaying the exact arguments. See the [approval example](examples/harvie_like.py)
and [checkpoint and idempotency guidance](docs/capabilities/personal.md).

Read the [architecture decisions](docs/research/decisions.md) and
[evaluation report](docs/evaluation.md). Reported token limits use provider metadata
and stop subsequent calls once the limit is reached. They can overshoot on the last
call. Token and cost fields may be unavailable. Quality depends on the supplied
model, tools and source material.
