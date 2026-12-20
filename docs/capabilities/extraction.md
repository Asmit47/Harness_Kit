# Extraction harness

Use `ExtractionHarness(model).run(text=..., schema=...)` to convert document
text into validated Pydantic data. `text` accepts a string or a `Document`
with an ID. Results expose data, partial fields, exact evidence offsets into the
original string, coverage, missing fields, conflicts and validation errors.

The graph extracts from overlapping windows, validates source spans, merges
matching values, and optionally retries missing or invalid fields. Invalid
values and ambiguous quotes without disambiguating offsets are excluded. When a
reported offset is incorrect and the quote has one exact match, the harness
computes the original-document offset from that match.
Competing values remain conflicts. Only fully covered documents with valid,
resolved fields return complete data. Field names use Python names, including
when a schema defines aliases.

`ExtractionConfig` defaults to eight windows of 4,500 characters, 450 characters
of overlap, concurrency two, 12 model calls, 90 seconds, and a targeted repair
pass. Nested structures are extracted as complete top-level values. A nested
record split beyond the overlap may require preprocessing. OCR and file decoding
are host responsibilities. An exact quote verifies alignment with the supplied
text. It cannot guarantee semantic support for a normalized value.

Use [extract and check](../components/extract_and_check/README.md) when a
separate model pass should verify whether an exact span supports the proposed
field value. The component shares the Extraction harness stages and adds
verification and a bounded repair path.

[Architecture rationale](../research/decisions.md#extraction) ·
[Baseline and measurements](../evaluation.md) · [Local example](../../examples/extract_and_review.py)

| Dimension | Rating | Evidence |
|---|---|---|
| Reliability | Meets target | Bounded windows, missing evidence, and output validation tests pass |
| Correctness | Meets target | 30/30 scripted cases, with source offsets verified in tests |
| Efficiency | Meets target | 2.56 ms median runtime excluding callbacks, 1.2 model calls per fixture |
| Integration simplicity | Meets target | Installed-package example with a Pydantic schema passes |
| Failure recovery | Meets target | Invalid offsets, conflicts, partial coverage and repair tested |
| Test maturity | Meets target | Offline suite passes, Extraction module reached 96% line coverage |

Accuracy on real invoices and nested, multi-page documents remains
**unverified**.

The local Qwen3 4B results **need improvement**. The final targeted smoke test
passed 0/2 cases. Both returned partial results after invalid model output.
[Live evaluation details](../evaluation.md#live-qwen-smoke-test).
