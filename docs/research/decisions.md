# Phase 1 design research

The workflows are original implementations. The linked projects were studied for
execution patterns. Their code and prompts are not vendored.

## Research

[Open Deep Research's graph](https://github.com/langchain-ai/open_deep_research/blob/main/src/open_deep_research/deep_researcher.py)
uses explicit termination in the researcher loop and compresses research notes before
writing the report. Its graph uses a supervisor and delegated researchers, which add
coordination overhead for a library that accepts one read-only search interface.
Use a single bounded loop with concurrent searches and exact evidence excerpts.
[ALCE](https://arxiv.org/abs/2305.14627) evaluates whether citations support claims
and whether claims have citations. Preserve claim-level references, check them
mechanically, and evaluate semantic support separately. Compare with one search
and one generation call.

## Personal AI

The local Harvie checkout at `a004635` uses a typed Jev decision, selective context,
a generation/tool loop and an approval queue. Use the same division of responsibility
with caller-owned memory, event delivery and permissions. The MIT-licensed
[Agents from Scratch assistant](https://github.com/langchain-ai/agents-from-scratch/blob/main/src/email_assistant/email_assistant_hitl_memory.py)
shows triage, memory and human review for proposed tool calls. Use explicit tool
descriptors instead of maintaining a fixed list of sensitive tool names.
[LangGraph interrupt documentation](https://docs.langchain.com/oss/python/langgraph/interrupts)
explains that the interrupted node restarts on resume. Keep the approval node free
of side effects and dispatch in a subsequent node. Measure resulting application
state as in [τ-bench](https://arxiv.org/abs/2406.12045).

## Extraction

Apache-2.0 [LangExtract's resolver](https://github.com/google/langextract/blob/main/langextract/resolver.py)
tracks chunk offsets and supports exact and fuzzy alignment. Use overlapping
character windows with exact alignment, rejecting ambiguous matches unless the
model supplies a usable local offset. Apply schemas after merging. Keep competing
values visible. [ExtractBench](https://arxiv.org/abs/2602.12247) distinguishes missing
and hallucinated values and measures accuracy at the field level. Compare against
a single structured-output call on the same document.

## Review

MIT [LangGraph Reflection](https://github.com/langchain-ai/langgraph-reflection)
demonstrates a generator and evaluator with a terminating condition. Its README
includes a deterministic evaluator that can signal success without further
feedback. [Self-Refine](https://arxiv.org/abs/2303.17651) studies iterative
feedback and revision. [Anthropic's evaluator-optimizer pattern](https://www.anthropic.com/engineering/building-effective-agents)
fits tasks with clear criteria. Recheck candidate revisions under the original
rubric, enforce protected content in code and retain the best checked version.
Compare with one prompt combining review and revision.
