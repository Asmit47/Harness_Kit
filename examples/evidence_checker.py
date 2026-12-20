"""Run with python -m examples.evidence_checker. All model replies are scripted."""

import asyncio
import json
from time import perf_counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from harness_kit import ModelRequest
from harness_kit.components import EvidenceResult, EvidenceSource, acheck_evidence, evidence_node

DRAFT = "The launch is Tuesday. The rehearsal is Monday."


class State(TypedDict, total=False):
    hits: list[EvidenceSource]
    answer: str
    reply: str
    checks: EvidenceResult


def scripted_model(request: ModelRequest) -> dict:
    if request.stage == "evidence.identify":
        return {"claims": ["The launch is Tuesday.", "The rehearsal is Monday."]}
    if request.stage == "evidence.verify":
        return {
            "verdicts": [
                {
                    "claim_id": "C1",
                    "verdict": "unsupported",
                    "reason": "The notice gives a rehearsal date only.",
                    "evidence": [{"source_id": "notice", "quote": "The rehearsal is Monday."}],
                },
                {
                    "claim_id": "C2",
                    "verdict": "supported",
                    "reason": "The notice specifies Monday for the rehearsal.",
                    "evidence": [{"source_id": "notice", "quote": "The rehearsal is Monday."}],
                },
            ]
        }
    raise ValueError(request.stage)


def draft(_state: State) -> State:
    return {"answer": DRAFT}


def reply(state: State) -> State:
    return {"reply": state["answer"]}


def build_graph(*, with_checker: bool):
    graph = StateGraph(State)
    graph.add_node("draft", draft)
    graph.add_node("reply", reply)
    graph.add_edge(START, "draft")
    graph.add_edge("reply", END)
    if with_checker:
        graph.add_node(
            "check",
            evidence_node(
                scripted_model, draft_key="answer", sources_key="hits", result_key="checks"
            ),
        )
        graph.add_edge("draft", "check")
        graph.add_edge("check", "reply")
    else:
        graph.add_edge("draft", "reply")
    return graph.compile()


async def main() -> None:
    sources = [EvidenceSource(id="notice", text="The rehearsal is Monday.")]
    before = build_graph(with_checker=False)
    after = build_graph(with_checker=True)
    started = perf_counter()
    baseline = await before.ainvoke({"hits": sources})
    baseline_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    checked = await after.ainvoke({"hits": sources})
    checked_ms = (perf_counter() - started) * 1000

    report = checked["checks"]
    standalone = await acheck_evidence(draft=DRAFT, sources=sources, model=scripted_model)
    assert baseline["reply"] == checked["reply"] == DRAFT
    assert "checks" not in baseline
    assert report.verdicts == standalone.verdicts
    assert [item.verdict for item in report.verdicts] == ["unsupported", "supported"]
    print("Scripted demo using a fixed draft and a mock model.")
    print(f"Before, reply: {baseline['reply']}")
    print(f"After, reply:  {checked['reply']}")
    print("After, evidence report:")
    for item in report.verdicts:
        print(f"  {item.verdict}: {item.text} {item.reason}")
    print("Graph measurements (one execution each):")
    print(
        json.dumps(
            {
                "before": {"model_calls": 0, "tool_calls": 0, "elapsed_ms": round(baseline_ms, 3)},
                "after": {
                    "model_calls": report.metrics.model_calls,
                    "tool_calls": report.metrics.tool_calls,
                    "elapsed_ms": round(checked_ms, 3),
                },
            }
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
