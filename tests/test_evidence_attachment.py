from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Annotated, TypedDict
from zipfile import ZipFile

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages

from harness_kit.components import attach_evidence

SUPPORTED = "The rehearsal is Monday."
UNSUPPORTED = "The launch is Tuesday."
DRAFT = f"{SUPPORTED} {UNSUPPORTED}"
SOURCES = [{"id": "notice", "text": SUPPORTED}]


def model(request):
    assert request.stage == "evidence.verify"
    source = request.data["sources"][0]
    return {
        "verdicts": [
            {
                "claim_id": claim["id"],
                "verdict": "supported" if claim["text"] == SUPPORTED else "unsupported",
                "reason": "Fixture judgment.",
                "evidence": (
                    [{"source_id": source["id"], "quote": SUPPORTED}]
                    if claim["text"] == SUPPORTED
                    else []
                ),
            }
            for claim in request.data["claims"]
        ]
    }


def test_python_attachment_corrects_once_and_preserves_custom_state():
    calls = []
    result = {"final_answer": DRAFT, "answer": "internal note", "hits": SOURCES, "count": 7}

    def agent(*, state):
        calls.append(state)
        return result

    checked = attach_evidence(agent, model=model, answer="final_answer", sources="hits")
    output = checked(state={"id": 1})
    assert calls == [{"id": 1}]
    assert output["final_answer"].startswith(SUPPORTED)
    assert UNSUPPORTED not in output["final_answer"]
    assert output == {**result, "final_answer": output["final_answer"]}
    assert result["final_answer"] == DRAFT


@pytest.mark.parametrize("broken", [False, True])
async def test_async_return_preserves_a_supported_draft_or_falls_back(broken):
    async def agent(state):
        return " " + SUPPORTED + " "

    def verifier(request):
        if broken:
            raise TimeoutError("private provider detail")
        return model(request)

    checked = attach_evidence(agent, model=verifier)
    result = await checked({"sources": SOURCES})
    if broken:
        assert "couldn’t verify" in result
        assert SUPPORTED not in result
        assert "private" not in result
    else:
        assert result == " " + SUPPORTED + " "
    assert "couldn’t verify" in await checked({})


def test_ambiguous_answer_fields_require_mapping():
    checked = attach_evidence(lambda: {"answer": DRAFT, "draft": DRAFT}, model=model)
    with pytest.raises(ValueError, match="Set answer="):
        checked()


def test_does_not_remove_a_word_from_a_mixed_claim():
    draft = "The rehearsal is Monday and the launch is Tuesday."
    checked = attach_evidence(lambda: {"answer": draft, "sources": SOURCES}, model=model)
    assert "couldn’t verify an answer" in checked()["answer"]


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def test_langgraph_node_checks_before_checkpoint_and_ignores_old_tool_results():
    tool_id = "call-1"
    seen = []

    def chat(state: State, config: RunnableConfig):
        assert config["configurable"]["thread_id"] == "example"
        last = state["messages"][-1]
        if isinstance(last, HumanMessage) and last.content == "Find the date":
            return {
                "messages": AIMessage(
                    content="", tool_calls=[{"name": "search", "args": {}, "id": tool_id}]
                )
            }
        return {
            "messages": AIMessage(
                content=DRAFT,
                id=f"answer-{sum(isinstance(item, HumanMessage) for item in state['messages'])}",
                response_metadata={"model": "demo"},
            )
        }

    def tool(_state):
        return {"messages": [ToolMessage(name="search", content=SUPPORTED, tool_call_id=tool_id)]}

    def parse_result(message):
        seen.append(message.tool_call_id)
        return [{"id": "notice", "text": message.content}]

    graph = StateGraph(State)
    graph.add_node(
        "chat", attach_evidence(chat, model=model, source_tools={"search": parse_result})
    )
    graph.add_node("tool", tool)
    graph.add_edge(START, "chat")
    graph.add_conditional_edges(
        "chat", lambda state: "tool" if state["messages"][-1].tool_calls else "__end__"
    )
    graph.add_edge("tool", "chat")
    agent = graph.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "example"}}
    reply = agent.invoke({"messages": [HumanMessage(content="Find the date")]}, config)
    checked = reply["messages"][-1]
    assert checked.content.startswith(SUPPORTED)
    assert UNSUPPORTED not in checked.content
    assert checked.id == "answer-1" and checked.response_metadata == {"model": "demo"}
    assert agent.get_state(config).values["messages"][-1] == checked
    assert seen == [tool_id]

    follow_up = agent.invoke({"messages": [HumanMessage(content="Try again")]}, config)
    assert "couldn’t verify" in follow_up["messages"][-1].content
    assert seen == [tool_id]
    with pytest.raises(ValueError, match="answer node"):
        attach_evidence(agent, model=model)


@pytest.mark.parametrize("async_call", [False, True])
async def test_compiled_graph_final_invocation(async_call):
    class Answer(TypedDict, total=False):
        answer: str
        sources: list[dict[str, str]]

    graph = StateGraph(Answer)
    graph.add_node("chat", lambda _: {"answer": DRAFT, "sources": SOURCES})
    graph.add_edge(START, "chat")
    checked = attach_evidence(graph.compile(), model=model)
    if async_call:
        output = await checked.ainvoke({})
    else:
        import asyncio

        output = await asyncio.to_thread(checked.invoke, {})
    assert output["answer"].startswith(SUPPORTED)
    assert UNSUPPORTED not in output["answer"]
    with pytest.raises(ValueError, match="final-value"):
        await checked.ainvoke({}, stream_mode="messages")


def run_exported_components(tmp_path, script_args, example):
    script = Path(__file__).resolve().parents[1] / "tools/export_components.py"
    subprocess.run(
        [sys.executable, str(script), "--output", str(tmp_path), *script_args], check=True
    )
    isolated = tmp_path / "clean"
    isolated.mkdir()
    for path in tmp_path.glob("*.zip"):
        with ZipFile(path) as archive:
            archive.extractall(isolated)

    # Expose only Pydantic and its dependencies to a Python process with site imports disabled.
    for name in (
        "pydantic",
        "pydantic_core",
        "typing_extensions",
        "typing_inspection",
        "annotated_types",
    ):
        spec = importlib.util.find_spec(name)
        location = Path(spec.origin)
        location = location.parent if spec.submodule_search_locations else location
        (isolated / location.name).symlink_to(location, target_is_directory=location.is_dir())
    setup = """import importlib.util
import sys

sys.path.insert(0, ".")
for name in ("harness_kit", "langchain_core", "langgraph"):
    assert importlib.util.find_spec(name) is None, name
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-S", "-c", setup + example(isolated)],
        cwd=isolated,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.strip()


@pytest.mark.parametrize(
    "folder,expected",
    [
        (
            "evidence_checker",
            SUPPORTED + "\n\nI couldn’t verify every detail against the available sources.",
        ),
        (
            "action_confirmation",
            "Original reply\nYour ₹1,499 refund was completed.\n\n"
            "Checked reply\nThe action is pending.\nRefund writes in the checked run = 1",
        ),
        ("extract_and_check", "{'amount': 1499}"),
        ("rubric_checker", "Your request is pending."),
    ],
)
def test_exported_archive_runs_with_only_pydantic(tmp_path, folder, expected):
    def example(isolated):
        package = isolated / folder
        assert (package / "COMPONENT.md").is_file()
        assert (package / "requirements.txt").read_text(encoding="utf-8").startswith("pydantic")
        assert (package / "example.py").is_file()
        return f'import runpy\nrunpy.run_module("{folder}.example", run_name="__main__")'

    assert run_exported_components(tmp_path, ["--component", folder], example) == expected


def test_downloaded_checks_compose_with_one_model_reply_type(tmp_path):
    def example(_):
        return """
from action_confirmation import action_check, attach_checks
from evidence_checker import ModelReply, evidence_check
from extract_and_check import extract_check
from rubric_checker import rubric_check
from pydantic import BaseModel

class Receipt(BaseModel):
    amount: int

def model(request):
    if request.stage == "extraction.extract":
        result = {"fields": [{"field": "amount", "value": 1499, "quote": "Refund ₹1499."}]}
    elif request.stage == "extraction.verify":
        result = {"decisions": [{"index": 0, "verdict": "supported", "reason": "Exact amount"}]}
    elif request.stage == "evidence.verify":
        result = {"verdicts": [
            {"claim_id": "C1", "verdict": "unsupported", "reason": "No confirmation", "evidence": []}
        ]}
    else:
        assert request.stage == "review.evaluate"
        assert request.data["artifact"] == "I couldn’t confirm whether the action completed."
        result = {"checked": [0], "findings": []}
    return ModelReply(value=result, input_tokens=5, output_tokens=2)

def agent():
    return {
        "answer": "Refund completed.",
        "sources": [{"id": "policy", "text": "Refunds may be delayed."}],
        "document": "Refund ₹1499.",
    }

answer = attach_checks(
    agent,
    rubric_check(model=model, criteria=["Use a short status"]),
    action_check(),
    evidence_check(model=model),
    extract_check(model=model, schema=Receipt),
)
result = answer()
assert result["answer"] == "I couldn’t confirm whether the action completed."
assert result["extracted"] == {"amount": 1499}
print("Four independent downloads composed successfully.")
"""

    assert run_exported_components(tmp_path, [], example).startswith("Four independent downloads")
