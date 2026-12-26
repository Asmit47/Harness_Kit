"""Run one combination of exported packages in an isolated process."""

import asyncio
from importlib import import_module, util
import sys
from time import time
from typing import TypedDict

from pydantic import BaseModel

PACKAGES = ("action_confirmation", "evidence_checker", "extract_and_check", "rubric_checker")
SUPPORTED = "₹1,499 ka refund pending hai."
UNSUPPORTED = "Kal credit milega."
DRAFT = f"{SUPPORTED} {UNSUPPORTED}"
DOCUMENT = "Refund receipt amount: ₹1,499."


class Receipt(BaseModel):
    amount: int


class State(TypedDict, total=False):
    final_answer: str
    facts: list[dict]
    receipt_text: str
    operations: dict
    extracted: dict
    keep: str


def check_run(components, host, *, reverse, asynchronous):
    calls = []
    writes = []
    reads = []
    intent = {
        "user_id": "customer",
        "session_id": "chat",
        "operation_id": "refund-1",
        "effect": {"amount": 1499, "currency": "INR"},
    }
    packages = {name: import_module(name) for name in components}
    first = next(iter(packages.values()))

    def agent(_state):
        writes.append("refund-1")
        return {
            "final_answer": DRAFT,
            "facts": [{"id": "refund_status", "text": SUPPORTED}],
            "receipt_text": DOCUMENT,
            "operations": {
                "receipt": {"action_id": "local-1", "tool": "refund", "status": "succeeded"},
                "intent": intent,
            },
            "extracted": {"amount": 1599},
            "keep": "unchanged",
        }

    async def async_agent(state):
        return agent(state)

    async def lookup(query):
        reads.append(query.operation_id)
        return {
            "intent": intent,
            "status": "pending",
            "observed_at": time(),
            "evidence_ref": "refund-1",
        }

    async def model(request):
        calls.append(request.stage)
        if request.stage == "extraction.extract":
            value = {"fields": [{"field": "amount", "value": 1499, "quote": DOCUMENT}]}
        elif request.stage == "extraction.verify":
            value = {"decisions": [{"index": 0, "verdict": "supported", "reason": "Exact amount."}]}
        elif request.stage == "evidence.verify":
            value = {"verdicts": []}
            for claim in request.data["claims"]:
                supported = claim["text"] == SUPPORTED
                value["verdicts"].append(
                    {
                        "claim_id": claim["id"],
                        "verdict": "supported" if supported else "unsupported",
                        "reason": "Fixture verdict.",
                        "evidence": (
                            [{"source_id": "refund_status", "quote": SUPPORTED}]
                            if supported
                            else []
                        ),
                    }
                )
        else:
            assert request.stage == "review.evaluate"
            value = {"checked": [0], "findings": []}
            if UNSUPPORTED in request.data["artifact"]:
                value["findings"] = [
                    {
                        "criterion": 0,
                        "severity": "blocking",
                        "message": "The credit date is unknown.",
                        "quote": UNSUPPORTED,
                    }
                ]
        # One folder's reply class must be accepted by the other folders.
        return first.ModelReply(value=value, input_tokens=9, output_tokens=5)

    checks = []
    if "action_confirmation" in packages:
        checks.append(
            packages["action_confirmation"].action_check(actions="operations", lookup=lookup)
        )
    if "evidence_checker" in packages:
        checks.append(packages["evidence_checker"].evidence_check(model=model, sources="facts"))
    if "extract_and_check" in packages:
        checks.append(
            packages["extract_and_check"].extract_check(
                model=model, schema=Receipt, document="receipt_text"
            )
        )
    if "rubric_checker" in packages:
        checks.append(
            packages["rubric_checker"].rubric_check(
                model=model, criteria=["Omit an unconfirmed credit date."]
            )
        )
    if reverse:
        checks.reverse()
    wrapped = first.attach_checks(
        async_agent if asynchronous else agent, *checks, answer="final_answer"
    )

    if host == "langgraph":
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import START, StateGraph

        builder = StateGraph(State)
        builder.add_node("answer", wrapped)
        builder.add_edge(START, "answer")
        graph = builder.compile(checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "refund"}}

        if asynchronous:

            async def run():
                reply = await graph.ainvoke({}, config)
                saved = await graph.aget_state(config)
                return reply, saved.values

            reply, saved = asyncio.run(run())
        else:
            reply = graph.invoke({}, config)
            saved = graph.get_state(config).values
        assert saved["final_answer"] == reply["final_answer"]
    else:
        reply = asyncio.run(wrapped({})) if asynchronous else wrapped({})

    assert reply["keep"] == "unchanged"
    assert writes == ["refund-1"]
    assert reads == (["refund-1"] if "action_confirmation" in packages else [])
    expected_calls = []
    if "extract_and_check" in packages:
        assert reply["extracted"] == {"amount": 1499}
        expected_calls += ["extraction.extract", "extraction.verify"]
    else:
        assert reply["extracted"] == {"amount": 1599}
    if "evidence_checker" in packages:
        expected_calls.append("evidence.verify")
    if "rubric_checker" in packages:
        expected_calls.append("review.evaluate")
        if "action_confirmation" not in packages and "evidence_checker" not in packages:
            expected_calls.append("review.evaluate")
    assert calls == expected_calls

    if "action_confirmation" in packages:
        expected = "The action is pending."
    elif "evidence_checker" in packages:
        expected = SUPPORTED + "\n\nI couldn’t verify every detail against the available sources."
    elif "rubric_checker" in packages:
        expected = SUPPORTED
    else:
        expected = DRAFT
    assert reply["final_answer"] == expected


if __name__ == "__main__":
    host = sys.argv[1]
    components = sys.argv[2:]
    assert util.find_spec("harness_kit") is None
    if host == "python":
        assert util.find_spec("langchain_core") is None
        assert util.find_spec("langgraph") is None
    for name in PACKAGES:
        assert (util.find_spec(name) is not None) == (name in components)
    for reverse in (False, True):
        for asynchronous in (False, True):
            check_run(components, host, reverse=reverse, asynchronous=asynchronous)
