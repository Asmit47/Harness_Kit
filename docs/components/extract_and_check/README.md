# Extract and check

Use this component when a field needs both an exact source span and a separate
judgment that the span supports the value. You supply decoded document text, a
Pydantic model class and a model. The component extracts candidates, checks
their evidence and can attempt one targeted repair pass under the same budget.
Use the [portable component guide](COMPONENT.md) to attach it in Python or
LangGraph.

## Call it from Python

```python
from pydantic import BaseModel

from harness_kit.components import extract_and_check


class Invoice(BaseModel):
    amount: int


report = extract_and_check(text="Amount: 42", schema=Invoice, model=my_model)
print(report.data, report.evidence)
```

Use `await aextract_and_check(...)` in an existing LangGraph node and return
the result under your chosen state key. You can supply a `Document` with an ID
in place of plain text. `ExtractionConfig` controls window size, overlap,
concurrency, the window cap and whether repair runs. An explicit `limits`
argument overrides the config's model and timing budget.

| Field | Meaning |
|---|---|
| `data` | Validated schema instance when required values are resolved and successful extraction windows cover the document. |
| `partial_data` | Checked values that survived schema validation, including on a partial run. |
| `evidence` | Supporting quotes and absolute character offsets for retained values. The end offset is exclusive. |
| `decisions` | Each judged field, value and span with its verdict and reason, including rejected proposals from before repair. |
| `conflicts` | Distinct type-valid values for the same field. These remain unresolved and are excluded from repair. |
| `missing_fields`, `validation_errors`, `covered_chars` | Outstanding required fields, schema errors and the number of original characters covered by successful extraction windows. |

The component uses exact span alignment and strict field validation before
judging the nonconflicting field/value/span pairs in one batch. A field needs a
supporting span to enter `partial_data`. Ambiguous and unavailable checks stay
unresolved. A repaired value needs its own check. A model-level schema validator
that changes a checked value causes that field to be withheld. Optional schema
defaults can appear in `data`. Use `evidence` and `partial_data` to identify
values actually found in the document.

## Run the integration example

```sh
python -m examples.extract_and_check
```

Both versions of the host graph receive the same invoice and a scripted
proposal of `99` alongside the genuine quote “Amount: 42.” The plain Extraction
path accepts the type-valid value. The checked path rejects it, asks for repair
once and keeps `42` after checking it. The example uses one scripted model
call before and four after, with no tool calls in either path.

## Permissions, cost and limits

- Your model sees window text, the target schema and the spans being checked.
  Supply only data the host can share with that model. The component has no
  tools for searching, writing, reading files or running OCR.
- The subgraph makes one extraction call per attempted window and one batched
  judgment when there are candidates to check. It can make one targeted repair
  pass across eligible windows and judge new proposals once. All stages share
  the same limits and bounded retries. A repair aimed at only some fields
  cannot establish full coverage for a failed window.
- Use the original Extraction harness when strict types and exact offsets are
  sufficient. Skip this component when exact source text is unavailable or
  when the task requires authoritative verification. A model can miss fields
  or misread a quote. Short spans and windows can miss important context.
- The checker judges the spans it receives and cannot detect every competing
  value elsewhere in the document. Nested objects must fit in a supporting
  span. Excess context and exhausted budgets can yield partial results.

## Offline evaluation

```sh
python -m pip install -e ".[dev]"
pytest --cov=harness_kit --cov-fail-under=90
python -m examples.extract_and_check
python -m benchmarks.extract_and_check --repetitions 20 --out extract-offline.json
```

Six synthetic cases compare one structured extraction call, the original
Extraction harness and the checked component. Each method sees the same text
and candidate proposals. Repair is disabled to isolate the verification step.
The exact-span score requires a correct value and quote at the expected
position. Scripted judgments exercise the workflow and do not measure model
accuracy.

| Offline fixture outcomes | Field precision | Field recall | Correct values with exact spans | Wrong values accepted per pass |
|---|---:|---:|---:|---:|
| One structured call | 40% | 67% | 1 | 3 |
| Extraction | 50% | 67% | 2 | 2 |
| Extract and check | 100% | 67% | 2 | 0 |

| Offline timing and calls | Median | p95 | Model calls per pass | Tool calls per pass |
|---|---:|---:|---:|---:|
| One structured call | 0.42 ms | 0.49 ms | 6 | 0 |
| Extraction | 4.40 ms | 5.13 ms | 6 | 0 |
| Extract and check | 5.50 ms | 5.92 ms | 10 | 0 |

Timing is from 20 repetitions on macOS with Python 3.12.12 and a scripted
model. Live model quality, latency and cost remain unverified.

## Design references

- Use exact character locations for extraction provenance as in LangExtract.
  Harness Kit's existing alignment requires an exact match and the added
  judgment checks the value separately. [LangExtract](https://github.com/google/langextract)
- Preserve Pydantic's strict validation so schema acceptance checks types
  independently of evidence support. [Pydantic strict mode](https://docs.pydantic.dev/latest/concepts/strict_mode/)
- Reuse the distinction between the presence of a quote and semantic support.
  Here the unit of verification is a typed field value and its source span.
  [ALCE paper](https://arxiv.org/abs/2305.14627)

The component reuses Harness Kit's extraction stages, execution budgets and
evidence judgment prompt. No third-party code was copied.
