from time import time
from typing import TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from pydantic import BaseModel

from harness_kit.components import (
    action_check,
    attach_action,
    attach_checks,
    check_rubric,
    evidence_check,
    extract_check,
    rubric_check,
)


class Receipt(BaseModel):
    amount: int


def action_record(operation, observed_operation=None):
    intent = {
        "user_id": "customer",
        "session_id": "session",
        "operation_id": operation,
        "effect": {"amount": 1499, "currency": "INR"},
    }
    record = {"tool": "refund", "action_id": operation, "status": "succeeded"}
    return {
        "receipt": record,
        "intent": intent,
        "observation": {
            "intent": {**intent, "operation_id": observed_operation or operation},
            "status": "completed",
            "observed_at": time(),
            "evidence_ref": operation,
        },
    }


def test_action_status_requires_a_matching_destination_effect_for_each_operation():
    result = {
        "answer": "Both refunds completed and I sent an email.",
        "receipts": [action_record("a"), action_record("b", "a")],
    }
    checked = attach_action(lambda: result, actions="receipts")()
    assert (
        checked["answer"] == "Action 1 completed.\nI couldn’t confirm whether action 2 completed."
    )
    assert result["answer"] == "Both refunds completed and I sent an email."


def test_missing_action_data_cannot_allow_success_claim():
    for actions in (None, [], {"receipt": {"status": "succeeded"}}):
        answer = attach_action(lambda: {"answer": "The refund completed.", "actions": actions})
        assert answer()["answer"] == "I couldn’t confirm whether the action completed."


def test_rubric_pass_requires_coverage_and_no_blockers():
    criteria = ["State the refund status", "Give the date if known"]
    incomplete = check_rubric(
        artifact="The refund is pending.",
        criteria=criteria,
        model=lambda _: {"checked": [0], "findings": []},
    )
    assert incomplete.status == "partial"
    assert incomplete.checked_criteria == [0]
    assert not incomplete.passed
    blocked = check_rubric(
        artifact="The refund is pending.",
        criteria=criteria,
        model=lambda _: {
            "checked": [0, 1],
            "findings": [{"criterion": 1, "severity": "blocking", "message": "Missing date"}],
        },
    )
    assert blocked.status == "completed"
    assert blocked.checked_criteria == [0, 1]
    assert not blocked.passed


def test_extraction_cannot_replace_inputs_used_as_action_authority():
    with pytest.raises(ValueError, match="cannot overwrite a check input"):
        attach_checks(
            lambda: None,
            extract_check(model=lambda _: {}, schema=Receipt, result="refund_record"),
            action_check(actions="refund_record"),
        )


def test_composed_langgraph_checks_run_before_checkpointing():
    class State(TypedDict, total=False):
        answer: str
        document: str
        actions: dict
        sources: list[dict[str, str]]
        extracted: dict

    stages = []
    writes = []
    lookups = []
    pending = action_record("refund-1")
    pending["observation"]["status"] = "pending"

    def draft(_state):
        writes.append("refund-1")
        return {
            "answer": "The refund was completed tomorrow.",
            "document": "Refund amount: ₹1499.",
            "actions": {"receipt": pending["receipt"], "intent": pending["intent"]},
            "sources": [{"id": "policy", "text": "No guaranteed credit date."}],
            "extracted": {"amount": 1599},
        }

    def lookup(intent):
        lookups.append(intent.operation_id)
        return pending["observation"]

    def model(request):
        stages.append(request.stage)
        if request.stage == "extraction.extract":
            return {
                "fields": [{"field": "amount", "value": 1499, "quote": "Refund amount: ₹1499."}]
            }
        if request.stage == "extraction.verify":
            return {"decisions": [{"index": 0, "verdict": "supported", "reason": "Exact amount."}]}
        if request.stage == "evidence.verify":
            return {
                "verdicts": [
                    {
                        "claim_id": "C1",
                        "verdict": "unsupported",
                        "reason": "No date.",
                        "evidence": [],
                    }
                ]
            }
        assert request.stage == "review.evaluate"
        assert request.data["artifact"] == "The action is pending."
        return {
            "checked": [0],
            "findings": [
                {"criterion": 0, "severity": "blocking", "message": "Missing completion date"}
            ],
        }

    graph = StateGraph(State)
    graph.add_node(
        "answer",
        attach_checks(
            draft,
            rubric_check(model=model, criteria=["Include the completion date"]),
            action_check(lookup=lookup),
            evidence_check(model=model),
            extract_check(model=model, schema=Receipt),
        ),
    )
    graph.add_edge(START, "answer")
    agent = graph.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "refund"}}
    reply = agent.invoke({}, config)
    assert reply["answer"] == "The action is pending."
    assert reply["extracted"] == {"amount": 1499}
    assert agent.get_state(config).values["answer"] == reply["answer"]
    assert writes == lookups == ["refund-1"]
    assert stages == [
        "extraction.extract",
        "extraction.verify",
        "evidence.verify",
        "review.evaluate",
    ]
