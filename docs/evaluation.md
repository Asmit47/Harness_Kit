# Phase 1 evaluation

For the current portable components, see the [Phase 4 reliability results](reliability.md).

See the Phase 2 reports for [evidence checking](components/evidence/README.md#offline-evaluation),
[action confirmation](components/action/README.md#offline-evaluation) and
[extract and check](components/extract_and_check/README.md#offline-evaluation)
for component benchmarks and runnable demos.

## Reproduce

```sh
python -m pip install -e ".[dev]"
pytest --cov=harness_kit --cov-fail-under=90
python -m benchmarks.run --out docs/benchmark-offline.json
python -m benchmarks.run --ollama-model qwen3:4b --repetitions 3 --out live-results.json
```

The runner also accepts `--model module:factory` with a caller-supplied chat model
or callable. Start Ollama separately when using that backend. Live benchmarks
default to three repetitions per scenario. Use `--harness` and `--cases` to make
smaller evaluations. Run records include scenario ID, repetition, outcome, status,
call counts, timings, error codes and reported tokens. Provide both per-million
token prices to estimate USD cost for fully measured runs.

## Acceptance criteria

The required offline suite must pass with at least 90% source line coverage.
Deterministic tests exercise graph entry points, configuration, source attribution,
schema validation, write approval, user isolation, bounds, and failure recovery.
A result claiming completion must have valid references and schema data where
applicable. A denied or invalid approval must result in zero tool writes.

Capability reports rate the evidence for deterministic behavior. A rating of
**Meets target** requires all relevant required tests to pass, at least 90% line
coverage for test maturity, a successful packaged example for integration, and all
30 scripted fixture cases for deterministic correctness. Efficiency uses median
runtime under 10 ms after excluding callback time on the observed local run as the offline
target. **Needs improvement** marks a measured miss. **Unverified** denotes
capabilities without sufficient evidence. Neither passing fixtures nor the runtime
target is a production quality claim.

## Deterministic evaluation

Same scenario inputs, simulated tools and model fixture per harness and baseline.
Thirty scenarios per harness cover five fixture families with six variations each.
The mock responses are scripted to exercise graph behavior. They cannot measure
a model's ability to generate correct judgments. Review's deterministic validator
is part of the harness and its independent scoring rule also checks the baseline.

| Harness | Harness / baseline cases passed | Median harness / baseline | p95 harness / baseline | Mean model calls harness / baseline | Mean tool calls harness / baseline |
|---|---:|---:|---:|---:|---:|
| Research | 30/30 · 24/30 | 3.63 / 0.57 ms | 7.59 / 0.67 ms | 2.80 / 1.00 | 1.20 / 1.00 |
| Personal AI | 30/30 · 30/30 | 5.63 / 0.95 ms | 7.55 / 1.56 ms | 2.80 / 1.80 | 1.00 / 1.00 |
| Extraction | 30/30 · 30/30 | 2.63 / 0.47 ms | 4.15 / 0.64 ms | 1.20 / 1.00 | 0.00 / 0.00 |
| Review | 30/30 · 30/30 | 2.94 / 0.19 ms | 3.54 / 0.26 ms | 2.60 / 1.00 | 1.80 / 0.00 |

The simpler Research baseline missed six scripted cases whose answer required a
follow-up query. The other baselines matched scripted outcomes with fewer model
calls. The median time excluding callbacks for the harnesses was approximately
2.56–5.27 ms. This metric includes graph scheduling, input/output validation and
bookkeeping. Concurrent callback intervals can overlap. Treat it as an
approximation. Mocks report no tokens or cost. The runs recorded zero retries and
budget exhaustions. See the [individual records](benchmark-offline.json).

The benchmark JSON also records individual signals. All emitted fixture citations
matched their expected source excerpts. The 12 Personal AI approval or rejection
scenarios ended in their expected state with zero unexpected writes. Extraction
recorded 30 true-positive scalar values and zero false positives or false negatives.
Review corrected 30 rubric defects without a protected-text regression.

## Test runs

The offline suite ran on CPython 3.11.15, 3.12.12, 3.13.11, and 3.14.0.
All 63 tests passed on each version. The Python 3.12 coverage run reached
96% source line coverage. Ruff, mypy,
the source distribution and wheel build, and examples from isolated wheel
installs all passed. The repository includes a GitHub Actions matrix for the
same supported versions.

## Phase 1 checklist

| Requirement | Evidence |
|---|---|
| Four complete importable graphs and practical use cases | [Public APIs and quick start](../README.md) |
| Architectural research and attribution | [Source review and rationale](research/decisions.md) |
| Bring-your-own model, tools, and memory where applicable | [Local assistant example](../examples/harvie_like.py) |
| Typed inputs, outputs, configuration, and metrics | Pydantic results, typed callable contracts, and installed `py.typed` marker |
| Predictable termination, bounded context, and failure handling | Workflow limits, timeout tests, explicit partial results, and sanitized issue codes |
| Output checks and safety properties | Evidence validation, schema validation, review rechecks, user isolation, and write approval tests |
| Unit, integration, edge-case and regression tests | Offline pytest suite and installed examples |
| Measured latency, runtime overhead and calls | Deterministic benchmark and baseline comparison above |
| Reproducible live evaluation | Optional benchmark runner with model and token metadata |
| Capability ratings and limitations | Four capability reports, linked from the [README](../README.md) |

## Live Qwen smoke test

The initial run used the installed Qwen3 4B model through Ollama, five synthetic
cases per workflow and a single repetition. It used the original adapter before
the Ollama grammar compatibility fix and the source-offset recovery change.
This run is too small to support production or general model quality claims.
No token pricing was supplied.

| Workflow | Harness / baseline cases passed | Median harness / baseline | Harness reported input / output tokens |
|---|---:|---:|---:|
| Research | 4/5 · 1/5 | 54.0 / 8.56 s | 3,901 / 2,973 across 21 of 23 calls |
| Personal AI | 0/5 · 0/5 | 3.02 / 0.16 s | 638 / 171 across 5 of 10 calls |
| Extraction | 1/5 · 0/5 | 10.0 / 4.65 s | 1,771 / 697 across 10 calls |
| Review | 1/5 · 2/5 | 13.8 / 2.49 s | 1,802 / 887 across 10 calls |

The Research workflow passed more cases in this sample at a substantial
latency cost. Its failed case needed follow-up discovery. The Personal AI
adapter received an Ollama grammar error on each action generation call, including
the baseline, so the first run did not exercise actual approvals. Extraction
had exact-span validation failures. Review underperformed its baseline on this
sample. See the [initial run records](benchmark-qwen-smoke.json).

The first targeted rerun removed the grammar error, but the model returned
schema-shaped objects where the workflows expected actual JSON values. Both
workflows and both baselines scored 0/2 on this rerun. Personal AI rejected the
malformed arguments without executing a write. The runner now uses JSON mode
for schemas with unrestricted JSON fields and still validates against the
original Pydantic contracts. The prompts give examples of actual argument and
field values. See the [Personal AI structured-output rerun](benchmark-qwen-personal-structured-retest.json)
and the [Extraction structured-output rerun](benchmark-qwen-extraction-structured-retest.json).

With JSON mode and explicit examples, Personal AI passed both targeted approval
cases with zero unexpected writes. The baseline passed neither. Extraction and
its baseline passed neither of the two targeted cases. The model's responses
failed the typed output contract and the harness returned partial results.
This is a live compatibility limitation for this model and configuration.
See the [final Personal AI rerun](benchmark-qwen-personal-retest.json) and
[final Extraction rerun](benchmark-qwen-extraction-retest.json).
