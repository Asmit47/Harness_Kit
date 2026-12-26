# Phase 4 reliability results

The offline suite passed **171 tests with 95.32% line coverage** on macOS with CPython 3.12.12. The `0.2.1` source distribution, wheel and four component ZIPs built successfully.

## Portable component matrix

The archive tests ran each of the 15 nonempty component combinations outside the checkout. Each test directory contained only the selected component folders. The plain Python runs had Pydantic and its dependencies. The LangGraph runs used downloaded components with graph dependencies and an in-memory checkpointer.

| Host | Component combinations | Invocations |
|---|---:|---:|
| Plain Python | 15 | 60 |
| LangGraph | 15 | 60 |

Each combination ran with both check orders and with sync and async hosts. The case used a Hinglish refund reply, a ₹1,499 receipt and custom state fields. The assertions checked the returned text and fields, unrelated state, model calls, authorized reads and simulated writes. The LangGraph cases also compared the checked reply with the saved state.

Two additional layouts mixed `0.2.0` and `0.2.1` downloads, once with Action Confirmation and Extract-and-Check on the older version and once with Evidence Checker and Rubric Checker on the older version. All 16 mixed-version invocations passed across both hosts, check orders and invocation modes. The older archives were rebuilt from commit `1d13b1a`. These cases checked composition and shared model reply types. Use the updated download for the fixes below.

## Failures reproduced and fixed

| Failure | Checked behavior in 0.2.1 |
|---|---|
| An assistant tool request carried unchecked prose into a checkpoint. | The tool call and arguments survive. The draft text stays out of the checkpoint. |
| A malformed tool call let a terminal reply bypass verification. | When there is no valid tool request, the reply goes through the configured checks. |
| Repeated call IDs or tool results fed ambiguous evidence to the verifier. | The adapter uses only uniquely paired results from the current turn. It skips failed and mismatched results. |
| An incomplete model reply envelope raised during verification. | The checker treats it as invalid output and returns the uncertainty response. |
| An invalid lookup deadline could reach the host before validation. | The attachment rejects it before the host runs. |

The failure tests also cover missing and conflicting evidence, an ambiguous rubric quote, malformed provider output, lookup timeouts, and unavailable lookup permissions. The interruption test resumes an approved action, cancels while the checker is waiting, and resumes again. The saved checkpoint contains no draft and the simulated write occurs once.

## Integration boundaries

- Display checked state updates or final output. Raw provider streams can publish text before a check runs. Send progress separately and use the checked message for reload and next-turn context.
- For resumable writes, record the destination operation ID and receipt before drafting the reply. The host controls write retries, permissions and the action records for each turn.
- Extract-and-Check alone verifies structured fields. Add a reply checker when the same workflow also needs to verify prose.
- The checks used scripted models and simulated destinations. They leave live-model correctness, latency and token cost for the LanggraphAgent comparison.

## Reproduce

From the checkout with development dependencies installed, run the archive matrix and the boundary tests.

```sh
python -m pytest -q tests/test_portable_reliability.py tests/test_reliability_boundaries.py
python -m pytest --cov=harness_kit --cov-fail-under=90
python tools/export_components.py
```

The archive matrix and boundary tests are part of the regular test suite. They require no provider credentials or network access.
