# Research harness

Use `ResearchHarness(model, search, config=...)` for questions that need source
discovery and cross-checking. A sync or async search callback accepts a query
and returns a sequence of `SearchHit(url, title, text)` objects. The caller can
reuse an existing read-only search tool through this interface.

The graph plans, searches concurrently, deduplicates URL and text, assesses
coverage, follows gaps, and verifies claim and conflict evidence before rendering.
The verifier checks reference IDs and exact quotes in code and uses a model to
assess entailment and relevance. One optional repair removes or corrects
unsupported material. Results include source excerpts, verified claims, conflicts,
gaps, and execution metrics. Conflicts and unresolved gaps produce partial results.

Research shares exact-reference checks and the entailment instruction with the
[standalone evidence checker](../components/evidence/README.md). Use that
component when your application already has a draft and its source text.

`ResearchConfig` controls rounds (3), concurrency (3), sources (12), quote context
per source (1,000 characters), and repair. Limits default to 12 model calls,
8 tool calls and 120 seconds. Retries on timeouts and connection failures count
against the same budgets.

[Architecture rationale](../research/decisions.md#research) ·
[Baseline and measurements](../evaluation.md) · [Local integration](../../examples/harvie_like.py)

| Dimension | Rating | Evidence |
|---|---|---|
| Reliability | Meets target | Offline timeout, retry, duplicate, no-evidence, and termination tests pass |
| Correctness | Meets target | 30/30 scripted cases, including conflicts and follow-ups |
| Efficiency | Meets target | 3.18 ms median runtime excluding callbacks, 2.8 model calls per fixture |
| Integration simplicity | Meets target | Installed-package Harvie-like example passes |
| Failure recovery | Meets target | Unsupported citations omitted, unresolved gaps carried through, budgets enforced |
| Test maturity | Meets target | Offline suite passes, Research module reached 95% line coverage |

Semantic citation judgments depend on the model and are **unverified at
production scale**. A matching excerpt does not establish that a source is true.
Excerpts may omit important qualifications. The harness sees only what the
search tool returns and does not fetch or authenticate pages itself.
