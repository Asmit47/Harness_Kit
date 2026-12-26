import asyncio
from collections import Counter
import json
from time import time
from typing import Annotated, TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, StreamWriter, interrupt

from harness_kit import Limits, ModelReply
from harness_kit.components import (
    action_check,
    attach_action,
    attach_checks,
    attach_evidence,
    attach_rubric,
    rubric_check,
)

_DRAFT = "Your refund completed and will arrive tomorrow."
_PENDING = "The action is pending."
_UNKNOWN = "I couldn’t confirm whether the action completed."


class State(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    actions: dict
    answer: str


def record(operation_id="refund-1"):
    return {
        "receipt": {"action_id": "local-1", "tool": "refund", "status": "unknown"},
        "intent": {
            "user_id": "customer",
            "session_id": "chat",
            "operation_id": operation_id,
            "effect": {"amount": 1499, "currency": "INR"},
        },
    }


def observation(intent, status="pending"):
    return {
        "intent": intent,
        "status": status,
        "observed_at": time(),
        "evidence_ref": "destination-event",
    }


def test_complete_reply_is_the_only_text_published_or_saved_through_the_tool_loop():
    writes = []
    next_turn_context = []
    verifier_only = "Internal rubric evaluator message"

    def chat(state: State, writer: StreamWriter):
        last = state["messages"][-1]
        if isinstance(last, HumanMessage) and last.content == "Refund this order":
            writer({"progress": "Checking refund status"})
            return {
                "messages": AIMessage(
                    content=_DRAFT,
                    tool_calls=[{"id": "write", "name": "refund", "args": {"order": "one"}}],
                )
            }
        if isinstance(last, HumanMessage):
            next_turn_context.extend(message.content for message in state["messages"])
        return {"messages": AIMessage(content=_DRAFT)}

    def refund(state: State):
        call = state["messages"][-1]
        assert isinstance(call, AIMessage) and call.tool_calls[0]["args"] == {"order": "one"}
        writes.append("refund-1")
        action = record()
        action["observation"] = observation(action["intent"])
        return {
            "actions": action,
            "messages": ToolMessage(content="Accepted", tool_call_id="write"),
        }

    def route(state: State):
        last = state["messages"][-1]
        return "refund" if isinstance(last, AIMessage) and last.tool_calls else "__end__"

    evaluator = FakeListChatModel(
        responses=[
            json.dumps(
                {
                    "checked": [0],
                    "findings": [
                        {"criterion": 0, "severity": "recommendation", "message": verifier_only}
                    ],
                }
            )
        ]
    )
    graph = StateGraph(State)
    graph.add_node(
        "chat",
        attach_checks(
            chat, action_check(), rubric_check(model=evaluator, criteria=["State the status."])
        ),
    )
    graph.add_node("refund", refund)
    graph.add_edge(START, "chat")
    graph.add_conditional_edges("chat", route)
    graph.add_edge("refund", "chat")
    agent = graph.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test"}}
    events = list(
        agent.stream(
            {"messages": [HumanMessage(content="Refund this order")]},
            config,
            stream_mode=["custom", "updates"],
        )
    )
    rendered = []
    for mode, event in events:
        if mode == "custom":
            rendered.append(event["progress"])
        if mode == "updates" and "chat" in event:
            message = event["chat"]["messages"]
            if not message.tool_calls:
                rendered.append(message.content)
    assert rendered == ["Checking refund status", _PENDING]
    assert all(
        _DRAFT not in message.content and verifier_only not in message.content
        for event in agent.get_state_history(config)
        for message in event.values.get("messages", [])
    )
    saved = agent.get_state(config).values["messages"]
    assert saved[-1].content == _PENDING
    agent.invoke({"messages": [HumanMessage(content="What happened?")]}, config)
    assert _PENDING in next_turn_context
    assert not any(_DRAFT in text or verifier_only in text for text in next_turn_context)
    assert writes == ["refund-1"]


def test_invalid_only_tool_request_cannot_bypass_a_terminal_check():
    message = AIMessage(
        content=_DRAFT,
        invalid_tool_calls=[
            {"id": "broken", "name": "refund", "args": "{", "error": "invalid JSON"}
        ],
    )
    checked = attach_action(lambda: {"messages": [message]})()
    assert checked["messages"][-1].content == _UNKNOWN
    assert checked["messages"][-1].invalid_tool_calls == message.invalid_tool_calls
    assert message.content == _DRAFT


def test_parallel_tool_results_must_pair_uniquely_in_the_current_turn():
    checked_sources = []

    def model(request):
        checked_sources.extend(request.data["sources"])
        return {
            "verdicts": [
                {
                    "claim_id": "C1",
                    "verdict": "supported",
                    "reason": "Valid current-turn excerpt.",
                    "evidence": [
                        {"source_id": source["id"], "quote": source["text"]}
                        for source in request.data["sources"]
                        if source["text"] == "Refund pending."
                    ],
                }
            ]
        }

    def calls(*ids):
        return AIMessage(
            content="",
            tool_calls=[{"id": id_, "name": "search", "args": {}} for id_ in ids],
        )

    def result(id_, text, **kwargs):
        return ToolMessage(content=text, tool_call_id=id_, **kwargs)

    def parse(message):
        return (
            [] if message.content == "No results" else [{"id": "excerpt", "text": message.content}]
        )

    history = [
        HumanMessage(content="First order"),
        calls("prior"),
        result("prior", "Prior refund completed."),
        HumanMessage(content="Second order"),
        calls(
            "one",
            "two",
            "duplicated",
            "duplicate_call",
            "duplicate_call",
            "failed",
            "empty",
            "wrong",
        ),
        result("two", "Destination has no credit date."),
        result("duplicated", "Ambiguous completion claim."),
        result("one", "Refund pending."),
        result("duplicated", "Second result for the same call."),
        result("duplicate_call", "One result for two calls."),
        result("failed", "Untrusted tool error.", status="error"),
        result("empty", "No results"),
        result("wrong", "Wrong source tool.", name="another_tool"),
        result("unmatched", "Unsolicited result."),
    ]

    def answer(_state):
        return {"messages": AIMessage(content="Refund pending.")}

    checked = attach_evidence(answer, model=model, source_tools={"search": parse})
    reply = checked({"messages": history})
    assert reply["messages"].content == "Refund pending."
    assert [source["text"] for source in checked_sources] == [
        "Destination has no credit date.",
        "Refund pending.",
    ]
    assert len({source["id"] for source in checked_sources}) == 2


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        {"verdicts": "invalid"},
        ModelReply.model_construct(input_tokens=1),
    ],
    ids=["no_output", "bad_schema", "missing_reply_value"],
)
def test_invalid_provider_response_does_not_publish_the_draft(invalid):
    wrapped = attach_evidence(
        lambda: {"answer": _DRAFT, "sources": [{"id": "dest", "text": "Pending"}]},
        model=lambda _: invalid,
    )
    assert wrapped()["answer"] == "I couldn’t verify an answer from the available sources."


@pytest.mark.parametrize("settings", [{"max_age_seconds": 0}, {"timeout_seconds": float("nan")}])
def test_invalid_lookup_limits_are_rejected_before_the_host_can_write(settings):
    def agent():
        pytest.fail("Invalid settings allowed the host to run")

    with pytest.raises(ValueError):
        attach_action(agent, **settings)


@pytest.mark.parametrize("failure", [TimeoutError, PermissionError])
async def test_unavailable_destination_does_not_retry_or_confirm_the_write(failure):
    calls = Counter()

    async def agent():
        calls["write"] += 1
        return {"answer": _DRAFT, "actions": record()}

    async def lookup(_intent):
        calls["read"] += 1
        raise failure("private provider message")

    checked = attach_action(agent, lookup=lookup)
    assert (await checked())["answer"] == _UNKNOWN
    assert calls == {"write": 1, "read": 1}


def test_rubric_does_not_invent_a_date_or_edit_an_ambiguous_quote():
    for quote in (None, "Repeat."):
        call_count = []

        def evaluator(request):
            call_count.append(request.stage)
            return {
                "checked": [0],
                "findings": [
                    {"criterion": 0, "severity": "blocking", "message": "Issue", "quote": quote}
                ],
            }

        checked = attach_rubric(
            lambda: "Repeat. Repeat.", model=evaluator, criteria=["Include the date."]
        )
        assert checked() == "I couldn’t verify that the answer meets the required criteria."
        assert call_count == ["review.evaluate"]


async def test_interrupt_and_cancel_resume_without_repeating_the_write():
    calls = Counter()
    checking = asyncio.Event()
    cancelled = asyncio.Event()

    def approval(_state):
        assert interrupt("Approve the simulated refund?")
        return {}

    def dispatch(_state):
        calls["write"] += 1
        return {"actions": record()}

    async def draft(_state):
        calls["draft"] += 1
        return {"answer": _DRAFT}

    async def lookup(intent):
        calls["read"] += 1
        if calls["read"] == 1:
            checking.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()
        return observation(intent.model_dump())

    graph = StateGraph(State)
    graph.add_node("approval", approval)
    graph.add_node("dispatch", dispatch)
    graph.add_node("answer", attach_action(draft, lookup=lookup))
    graph.add_edge(START, "approval")
    graph.add_edge("approval", "dispatch")
    graph.add_edge("dispatch", "answer")
    agent = graph.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "cancel"}}
    paused = await agent.ainvoke({}, config)
    assert paused["__interrupt__"] and calls == {}
    pending = asyncio.create_task(agent.ainvoke(Command(resume=True), config))
    await asyncio.wait_for(checking.wait(), timeout=5)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    await asyncio.wait_for(cancelled.wait(), timeout=5)
    saved = await agent.aget_state(config)
    assert "answer" not in saved.values
    assert calls["write"] == 1
    answer = await agent.ainvoke(None, config)
    assert answer["answer"] == _PENDING
    assert calls == {"write": 1, "draft": 2, "read": 2}


async def test_check_retry_budget_does_not_rerun_the_agent():
    calls = Counter()

    async def agent():
        calls["draft"] += 1
        return {"answer": _DRAFT, "sources": [{"id": "source", "text": "Refund pending."}]}

    async def late(_request):
        calls["verify"] += 1
        await asyncio.Future()

    wrapped = attach_evidence(
        agent,
        model=late,
        limits=Limits(model_calls=2, tool_calls=0, seconds=1, attempt_seconds=0.01, retries=1),
    )
    assert (await wrapped())["answer"] == "I couldn’t verify an answer from the available sources."
    assert calls == {"draft": 1, "verify": 2}
