# Evidence checker

Use the checker between drafting and replying when your application already has
the relevant source text. It reports which factual claims the supplied sources
support. Your reply step can show, log or act on the report.

## Call it from Python

```python
from harness_kit.components import check_evidence

report = check_evidence(
    draft="The launch is Tuesday.",
    sources=[{"id": "notice", "text": "The rehearsal is Tuesday."}],
    model=my_model,
)
for item in report.verdicts:
    print(item.verdict, item.text, item.reason)
```

Supply a LangChain chat model or a callable accepting `ModelRequest`. Use
`await acheck_evidence(...)` inside an event loop. Supply exactly one of
`draft` or `claims`. For claims, pass `EvidenceClaim` objects or mappings such as
`{"id": "launch", "text": "The launch is Tuesday."}`. Optional `evidence`
entries with a `source_id` and a `quote` give the model a starting point. The
checker can find other quotes in the supplied text. The caller assigns unique
claim and source IDs. Sources can be `EvidenceSource` objects or mappings with
`id` and `text`. Source metadata such as URLs stays with the host.

The result has one `ClaimVerdict` for each identified or supplied claim, in
order, with the claim ID, text, verdict, reason and any validated references.
Run status, errors, warnings and metrics are separate from the verdicts.

| Verdict | Meaning |
|---|---|
| `supported` | The model judged the claim to follow from the source context and the returned quotes matched the identified sources. |
| `unsupported` | Relevant support was absent or the supplied evidence contradicted the claim. |
| `uncertain` | The evidence conflicted, the context was ambiguous, or the checker could not finish verification. |

A completed check can contain any verdict. If claim identification fails, the
result has a failure status and an empty list. If the judging call fails, known
claims return as `uncertain`. Missing or duplicate judgments and invalid
references cause a partial result and uncertainty on the affected claims.
Limits and provider errors are exposed through status and sanitized error codes
where available. Inspect the run status before consuming verdicts automatically.
Invalid caller inputs such as duplicate IDs raise a validation error.

## Add it to an existing LangGraph

Replace the edge from `draft` to `reply` with two edges through the checker.
Declare the result key in your host state, for example `checks: EvidenceResult`
in a `TypedDict` (make it optional before the check runs).

```python
from harness_kit.components import evidence_node

graph.add_node(
    "check",
    evidence_node(my_model, draft_key="answer", sources_key="hits", result_key="checks"),
)
graph.add_edge("draft", "check")
graph.add_edge("check", "reply")
```

Run the resulting graph with `ainvoke`. The node reads your draft and sources
and returns only the configured result field. The included example runs the
same drafting and reply steps twice. A rehearsal notice supports the rehearsal
date and leaves the launch date unsupported. Both graphs return the same reply.

```sh
python -m examples.evidence_checker
```

## Permissions, cost and limitations

- The checker uses your model and sends the relevant input text to it. Supply
  only content your application has permission to share with that model. The
  component has no search, file, network or write tools of its own.
- A prose draft needs an identification call before the batched judgment.
  Supplied claims skip identification. Empty sources skip judgment and yield
  unsupported verdicts for known claims. The defaults allow up to four model
  attempts in 60 seconds, including bounded retries. Set `limits=Limits(...)`
  to control calls, deadlines and request size. Oversized requests return a
  structured error.
- The model can miss claims, split them poorly or misread qualifications,
  contradictions and quotes. Exact matching validates provenance within supplied
  text. Semantic support still depends on the model and on the context the host
  supplied. Passing claims explicitly avoids model-based claim selection.
- Skip this component for source discovery, source authentication, creative
  writing or any decision that requires verified truth. It cannot recover
  context the host left out or establish that the sources themselves are reliable.

## Offline evaluation

```sh
python -m pip install -e ".[dev]"
pytest --cov=harness_kit --cov-fail-under=90
python -m examples.evidence_checker
python -m benchmarks.evidence --repetitions 20 --out evidence-offline.json
```

The six fixed cases give both methods the same claims, candidate quotes and
source text. Labels are defined in the fixture set. The mock verifier supplies
scripted judgments, and the checker validates and preserves them. The quote-only
baseline accepts a claim whenever its nonempty set of quotes occurs in the
identified sources.

| Offline verdict handling | Correct cases | False support | Conflicts reported with both sources |
|---|---:|---:|---:|
| Quote-only baseline | 2/6 | 4 | 0 |
| Checker with scripted model | 6/6 | 0 | 1 |

The benchmark reports retries and budget stops as well as timing and calls.
On macOS with Python 3.12.12, 20 repetitions from the installed wheel produced
the following measurements. The call totals below are per pass through six cases.

| Offline timing and calls | Median | p95 | Model calls per pass | Tool calls per pass |
|---|---:|---:|---:|---:|
| Quote-only baseline | 0.0014 ms | 0.0017 ms | 0 | 0 |
| Checker with scripted model | 0.82 ms | 1.14 ms | 5 | 0 |

The demo measures the same graph before and after adding the node, with zero
model calls before and two scripted calls after for its prose draft. Timings
depend on the environment. The benchmark also reports claim coverage for a
scripted prose draft. Live model quality, latency and cost remain unverified.

## Design references

- ALCE separates citation quality from other output metrics. The checker uses
  separate claim identification in prose and source support judgments, and
  keeps exact reference checks in code. [ALCE paper](https://arxiv.org/abs/2305.14627)
- LangGraph documents how applications map fields between state schemas. This
  step needs no graph of its own, so the provided node maps the host's keys
  directly to the callable checker. [LangGraph subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs)

The implementation reuses Harness Kit's Research verification logic and runtime.
No third-party code or prompts were copied for this component.
