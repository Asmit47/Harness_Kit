# Harness Kit

**Plug-and-play reliability components for AI agents.**

Add evidence checking, action confirmation, source-verified extraction, and rubric-based review to an existing agent without rebuilding its workflow. Use your own model, tools, and agent state.

Python 3.11+ · Plain Python and LangGraph · Apache 2.0

## See it in action

An agent submits a refund request. Its draft claims the refund is complete, but the destination still reports a pending payment.

| Original reply | Checked reply |
|---|---|
| Your ₹1,499 refund was completed. | The action is pending. |

Action Confirmation checks the destination's actual status before the agent delivers its reply. The simulated quickstart performs one refund write; verification uses a read-only lookup.

```python
from action_confirmation import attach

reply = attach(reply, lookup=read_destination)
```

The example assumes the component folder is already in your project and the host supplies the action receipt, intended effect, and a trusted lookup. For a stateful LangGraph agent, attach the check at the answer node before compiling the graph so only the checked message is saved and displayed.

**[Try the five-minute quickstart](docs/components/quickstart.md)** — simulated tools, no model or payment credentials required.

## Standalone components

Choose only the checks your agent needs. Each works on its own or alongside the others.

| Component | What it does | Code | Import |
|---|---|---|---|
| [Evidence checker](docs/components/evidence/README.md) | Check a draft or claims against supplied sources and explain each verdict | [evidence.py](src/harness_kit/components/evidence.py) | `from harness_kit.components import check_evidence` |
| [Action confirmation](docs/components/action/README.md) | Check whether a destination recorded an intended effect after an ambiguous action result | [action.py](src/harness_kit/components/action.py) | `from harness_kit.components import confirm_action` |
| [Extract and check](docs/components/extract_and_check/README.md) | Extract typed values and verify that exact source spans support them | [extract.py](src/harness_kit/components/extract.py) | `from harness_kit.components import extract_and_check` |
| [Rubric checker](docs/components/rubric/COMPONENT.md) | Check a draft against criteria and report coverage and findings | [rubric.py](src/harness_kit/components/rubric.py) | `from harness_kit.components import check_rubric` |

For async applications, import `acheck_evidence`, `aconfirm_action`,
`aextract_and_check` or `acheck_rubric`. For a ready-made LangGraph evidence node, import
`evidence_node`.

## Portable components

From a checkout, run `python tools/export_components.py` to build individual folders and ZIPs in `dist`. Copy only the folder you need into your application. Each includes a component guide, requirements, and runnable example. No installation of the full Harness Kit library is required.

| Folder | Guide |
|---|---|
| `evidence_checker` | [Check a reply against trusted sources](docs/components/evidence/COMPONENT.md) |
| `action_confirmation` | [Confirm a destination outcome](docs/components/action/COMPONENT.md) |
| `extract_and_check` | [Use source-checked fields](docs/components/extract_and_check/COMPONENT.md) |
| `rubric_checker` | [Apply a rubric before replying](docs/components/rubric/COMPONENT.md) |

Use one attachment for multiple checks. The same API is available from
`harness_kit.components` for installed projects.

```python
from action_confirmation import action_check, attach_checks
from evidence_checker import evidence_check
from rubric_checker import rubric_check

answer = attach_checks(
    answer,
    evidence_check(model=model),
    action_check(lookup=read_destination),
    rubric_check(model=model, criteria=["Use a concise status message."]),
)
```

The host runs once. Checks apply extraction, evidence, action confirmation and
rubric evaluation in that order. On an action path, the destination status
determines the final reply. Keep these checks before display and storage.

## Reliability and evaluation

The [offline reliability report](docs/reliability.md) records:

- **171 passing tests**, with **95.32% line coverage**, for version 0.2.1.
- **All 15 nonempty component combinations** tested in plain Python and LangGraph, with sync/async hosts and different check orders.
- Tests covering missing or conflicting evidence, misleading tool results, pending actions, cancellation, and preservation of checked conversation history.

These tests use scripted models and simulated destinations. A controlled live-model comparison against a hand-written checker and an agent without checks is still pending; no production accuracy, latency, or token-cost improvement is claimed.

## Complete harnesses

Prefer a ready-made end-to-end workflow? The original LangGraph harnesses remain available.

| Harness | What it does | Code | Import |
|---|---|---|---|
| [Research](docs/capabilities/research.md) | Find sources, check citations and flag disagreements | [research.py](src/harness_kit/research.py) | `from harness_kit import ResearchHarness` |
| [Personal AI](docs/capabilities/personal.md) | Use scoped memory, run lookups and pause for write approval | [personal.py](src/harness_kit/personal.py) | `from harness_kit import PersonalHarness` |
| [Extraction](docs/capabilities/extraction.md) | Turn text into validated fields with exact source offsets | [extraction.py](src/harness_kit/extraction.py) | `from harness_kit import ExtractionHarness` |
| [Review](docs/capabilities/review.md) | Check a draft against a rubric and optionally revise it | [review.py](src/harness_kit/review.py) | `from harness_kit import ReviewHarness` |

## Install and run the full library

Run these commands from a checkout.

```sh
python -m pip install .
python -m examples.harvie_like
python -m examples.extract_and_review
python -m examples.evidence_checker
python -m examples.confirm_action
python -m examples.extract_and_check
```

The examples run offline and require no credentials.

## Use the complete harnesses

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
