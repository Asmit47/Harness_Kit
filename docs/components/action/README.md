# Action confirmation

A timed-out write may have taken effect even when the caller received no
response. Use action confirmation when the host can connect the original
attempt to an authoritative destination record. It works on its own or after
`PersonalHarness.resume`. It returns a separate result and keeps the receipt
intact.

## Call it from Python

```python
from harness_kit.components import ActionIntent, confirm_action

intent = ActionIntent(
    user_id="u1",
    session_id="s1",
    operation_id="invite-123",
    effect={"kind": "invitation", "recipient": "Alex"},
)
result = confirm_action(receipt, intent=intent, lookup=read_destination)
print(result.status, result.reason, result.evidence_ref, result.read_count)
```

The host binds the destination operation ID to the original approved attempt.
Use an ID the destination actually recognizes, such as a client-generated
operation ID passed with the write. A Personal AI action ID works only if the
destination knows it. The host authenticates the caller and authorizes the
lookup for the requested user, session and operation. The checker compares
the returned scope and operation ID with the intended ones. It also compares
the entire normalized effect, including value types.

Supply either an existing `ActionObservation` (or equivalent mapping) via
`observation`, or an explicitly authorized read via `lookup`. The lookup takes an
`ActionIntent` and returns an observation or `None`. Include the intent recorded
by the destination, its normalized status, the time it was read as Unix seconds
and an evidence reference. Build the observation from the destination record,
including the actual effect. Protected resources must still be authorized by
the lookup callback. For a definitive refusal, use `not_completed` only when
the destination guarantees the identified effect did not occur. A generic
provider error or an absent record does not carry that guarantee.

| Result | Meaning |
|---|---|
| `confirmed` | Fresh destination evidence matches the caller scope, operation and completed effect. |
| `not_completed` | The matching record shows a terminal failure, or the original receipt shows the write was rejected or skipped. |
| `unknown` | Correlation or evidence is missing, pending, mismatched, stale, invalid or unavailable. |

`reason` is a machine-readable code. If an accepted observation supplied the
result, `evidence_ref` identifies it. `read_count` is the number of lookup
invocations, and `elapsed_ms` measures the confirmation step.

## Add it to an existing workflow

Call it after dispatch and before reporting successful completion to the user.
Inside an async LangGraph node, call `await aconfirm_action(...)` and store the
result in your own state. This step uses zero model calls and invokes the
explicit lookup at most once. It does not execute or retry a write.

```sh
python -m examples.confirm_action
```

The offline example approves one simulated invitation. The destination stores
it and the dispatch callback raises a timeout. Personal AI returns an
`unknown` receipt. One read finds the saved invitation and the checker returns
`confirmed`. The write counter stays at one.

## When to skip it

- Skip it when the destination offers no reliable correlation ID or read
  access is unavailable. A successful callback or locally generated receipt
  alone cannot confirm the destination effect.
- A missing result can be caused by eventual consistency. Keep the outcome
  unknown and handle any future reconciliation in the host. The function
  makes one observation and does not poll.
- The defaults are a five-second read deadline and a 60-second maximum age
  for observations, including supplied observations. Future-dated observations
  remain unknown. Use synchronized clocks and set a freshness limit appropriate
  to the destination. A timed-out sync callback may still run, so use only
  read-only callbacks and prefer cancellation-aware async reads.
- The component trusts the host's normalized observation. It cannot
  authenticate a provider response, enforce destination permissions, or
  guarantee that an earlier effect has stayed in place.

## Offline evaluation

```sh
python -m pip install -e ".[dev]"
pytest --cov=harness_kit --cov-fail-under=90
python -m examples.confirm_action
python -m benchmarks.action --repetitions 20 --out action-offline.json
```

Each variant starts with the same eight simulated ambiguous receipts. The
fixtures include a lost response after completion, a definitive failure,
delayed visibility, mismatched caller and effect, a malformed record, lookup
timeout and stale evidence. The scoring labels require uncertainty whenever
the available observation is insufficient.

| Outcomes per pass | Resolved correctly | Unresolved | False confirmations |
|---|---:|---:|---:|
| Leave every timeout unknown | 0 | 8 | 0 |
| Confirm with one read | 2 | 6 | 0 |

| Offline timing and calls | Median | p95 | Reads per pass | Extra writes | Model calls |
|---|---:|---:|---:|---:|---:|
| Leave every timeout unknown | 0.0002 ms | 0.0003 ms | 0 | 0 | 0 |
| Confirm with one read | 0.22 ms | 0.29 ms | 8 | 0 | 0 |

These timings are from 20 repetitions on macOS with Python 3.12.12 and an
in-memory destination. Live service latency, reliability and lookup cost
remain unverified.

## Design references

- Use a caller-provided operation identifier to correlate intent with the
  destination. Apply the idea to observation only and leave retry policy with
  the host. [AWS on request identifiers](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/)
- Score against observed application state, as τ-bench does. The benchmark
  also measures uncertainty and verifies the write count. [τ-bench](https://arxiv.org/abs/2406.12045)

The component reuses Harness Kit's receipt type and runtime call accounting.
No third-party code was copied.
