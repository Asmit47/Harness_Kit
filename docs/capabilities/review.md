# Review harness

Use `ReviewHarness(model, evaluator=..., validators=...)` to review a text
artifact against explicit criteria. Supply a separate evaluator model if
desired, or sync or async validators that return typed `Finding` records.
Set `revise=False` for findings alone, or give exact substrings in `protected`
to require their preservation during revision.

The graph runs validators and evaluates the complete original rubric. It
checks finding indices and any quoted text before accepting feedback. Each
candidate is re-evaluated, and the harness keeps the best checked version.
It stops for no findings, no progress, repeated candidates, new blocking
criteria, protected text loss, or budget exhaustion. `evaluated` indicates
that the returned artifact received a complete evaluation. In review-only mode
a completed result can have blocking findings.

`ReviewConfig` defaults to two candidate revisions, six model calls, eight
validator calls, and a 60-second deadline. Artifacts must fit within the
configured request size. Validators should be read-only and are controlled by
the caller. The harness treats code as text and returns any suggested code
edits as text.

[Architecture rationale](../research/decisions.md#review) ·
[Baseline and measurements](../evaluation.md) · [Local example](../../examples/extract_and_review.py)

| Dimension | Rating | Evidence |
|---|---|---|
| Reliability | Meets target | Original artifact remains available and graph termination tests pass |
| Correctness | Meets target | 30/30 scripted rubric cases, including preservation and injected instructions |
| Efficiency | Meets target | 2.61 ms median runtime excluding callbacks, 2.6 model calls per fixture |
| Integration simplicity | Meets target | Installed-package review and revision example passes |
| Failure recovery | Meets target | Repeated, regressed, and unevaluated revisions are discarded |
| Test maturity | Meets target | Offline suite passes, Review module reached 98% line coverage |

A generative evaluator can miss defects, especially when it shares a model with
the reviser. General defect detection and improvement remain **unverified**
outside evaluated scenarios.

The local Qwen3 4B results **need improvement**. The harness passed 1/5 live smoke
cases and the simpler baseline passed 2/5.
[Live evaluation details](../evaluation.md#live-qwen-smoke-test).
