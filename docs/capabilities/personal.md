# Personal AI harness

Use `PersonalHarness(model, memory=..., read_tools=..., write_tools=...)` to
handle a personal assistant turn. The host supplies `user_id`, `session_id`,
conversation history, and optionally a turn-specific tool allowlist. Use `Tool.from_langchain(tool)` for an existing LangChain tool or
construct a `Tool` directly. A `Tool` has a name, description, Pydantic argument schema, and sync or async callback
receiving the validated argument object. Memory takes a `MemoryQuery` and
returns `Memory` records with provenance. Records outside the user or session
scope are filtered before model invocation.

The graph selects relevant memory and tools, then answers, asks for clarification,
proposes deferred work, or dispatches permitted tools. A write request is saved in a checkpoint and pauses the run. The host displays the proposal
and calls `resume` or `aresume` with the authenticated identity and an
`Approval(action_id, digest, decision)`. Approve a changed proposal by requesting
a new turn and reviewing the new arguments. A successful resume returns a
tool receipt. Each turn can invoke multiple reads and ends after one approved or
rejected write. Tool callbacks should raise on failure and return JSON-compatible
data on success.

Memory updates are suggestions anchored to the current user's message. Apply host
privacy rules before persisting them. The `check_in` and `acheck_in` methods
accept host-supplied events and IDs already seen. They return deduplicated
notices with priority and optional action suggestions. The host schedules work
and owns identity, storage, permissions and external integrations.

The default in-memory checkpointer runs within the process. Durable deployments
can supply an async-capable LangGraph checkpointer and must control access to it.
Approval tokens expire after 15 minutes by default. Resume preserves consumed
call counts and active time. Resume concurrency is guarded within a process.
For multi-worker deployment, the host must serialize approvals for each run and
use an external idempotency mechanism for side-effecting operations. A failed or
timed-out write has an unknown outcome and is never retried by the harness.
Store checkpoint contents according to host data-retention and security policies.

After receiving a receipt, the host can opt into
[action confirmation](../components/action/README.md) using an authoritative
observation or a read-only destination lookup. Approval and write dispatch
remain part of Personal AI. The host supplies the scope and the operation ID
that connects the receipt to the destination.

`PersonalConfig` defaults to six tool rounds, eight model calls, ten tool calls,
and 90 seconds of active time. Memory lookups use the tool budget. An optional
lightweight model can handle turn triage.

[Architecture rationale](../research/decisions.md#personal-ai) ·
[Baseline and measurements](../evaluation.md) · [Local integration](../../examples/harvie_like.py)

| Dimension | Rating | Evidence |
|---|---|---|
| Reliability | Meets target | Tool loop, checkpoint continuation, and take-no-action tests pass |
| Correctness | Meets target | 30/30 scripted state and approval outcomes |
| Efficiency | Meets target | 5.27 ms median runtime excluding callbacks, 2.8 model calls per fixture |
| Integration simplicity | Meets target | Installed-package example uses local model, memory, and approved write |
| Failure recovery | Meets target | Invalid, expired, concurrent, and replayed approvals tested, with zero retries after an ambiguous write |
| Test maturity | Meets target | Offline suite passes, Personal module reached 95% line coverage |

Sustained reliability with live models, real tools, and distributed workers
remains **unverified**.
