"""Host-driven personal assistance with explicit write approval."""

from __future__ import annotations

import hashlib
import hmac
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypedDict, cast
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, JsonValue, ValidationError

from .runtime import (
    Execution,
    Halt,
    Limits,
    Model,
    Result,
    Schema,
    Status,
    as_model,
    encode,
    graph_config,
    run_sync,
)

_RESUMING: set[str] = set()
_RESUME_LOCK = threading.Lock()
MemoryKind = Literal["persona", "session", "knowledge"]


class PersonalConfig(Schema):
    limits: Limits = Limits(model_calls=8, tool_calls=10, seconds=90)
    max_rounds: int = Field(default=6, ge=1, le=100)
    memory_items: int = Field(default=8, ge=1, le=100)
    observation_chars: int = Field(default=1800, ge=128, le=16000)
    approval_seconds: float = Field(default=900, gt=0, le=86400)


class Memory(Schema):
    user_id: str
    session_id: str | None = None
    kind: MemoryKind
    text: str = Field(min_length=1, max_length=3000)
    provenance: str = Field(min_length=1, max_length=500)


class MemoryQuery(Schema):
    user_id: str
    session_id: str
    query: str
    kinds: list[MemoryKind]
    limit: int


MemoryLookup = Callable[[MemoryQuery], Sequence[Memory] | Awaitable[Sequence[Memory]]]


class InMemoryLookup:
    def __init__(self, records: Sequence[Memory] = ()):
        self.records = tuple(record.model_copy(deep=True) for record in records)

    def __call__(self, query: MemoryQuery) -> list[Memory]:
        return [
            record.model_copy(deep=True) for record in self.records if _in_scope(record, query)
        ][: query.limit]


def _in_scope(record: Memory, query: MemoryQuery) -> bool:
    return (
        record.user_id == query.user_id
        and record.kind in query.kinds
        and (
            record.session_id == query.session_id
            if record.kind == "session"
            else record.session_id in {None, query.session_id}
        )
    )


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    description: str
    arguments: type[BaseModel]
    invoke: Callable[[BaseModel], Any]

    def __post_init__(self) -> None:
        if not self.name or not self.description or not issubclass(self.arguments, BaseModel):
            raise ValueError("Tool requires a name, description and Pydantic argument schema")

    @classmethod
    def from_langchain(cls, tool: BaseTool) -> Tool:
        """Wrap a LangChain tool so it can be registered as read-only or write-capable."""

        async def invoke(arguments: BaseModel) -> Any:
            return await tool.ainvoke(arguments.model_dump())

        schema = tool.get_input_schema()
        if not issubclass(schema, BaseModel):
            raise TypeError("Tool arguments must use Pydantic v2")
        return cls(tool.name, tool.description, schema, invoke)


class PendingAction(Schema):
    id: str
    run_id: str
    user_id: str
    session_id: str
    tool: str
    arguments: dict[str, JsonValue]
    digest: str
    expires_at: float


class Approval(Schema):
    action_id: str
    digest: str
    decision: Literal["approve", "reject"]


class ApprovalError(ValueError):
    """The action could not be matched to a resumable run for this caller."""


class ActionReceipt(Schema):
    action_id: str
    tool: str
    status: Literal["succeeded", "rejected", "unknown", "skipped"]
    observation: str = ""


class Event(Schema):
    id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=3000)


class Notice(Schema):
    event_id: str
    text: str = Field(min_length=1, max_length=900)
    priority: Literal["low", "normal", "high"]
    suggested_action: str | None = Field(default=None, max_length=900)


class NoticeList(Schema):
    notices: list[Notice] = Field(max_length=30)


class Decision(Schema):
    mode: Literal["chat", "answer", "action", "status", "work"]
    memory: list[MemoryKind] = Field(default_factory=list, max_length=3)
    tools: list[str] = Field(default_factory=list, max_length=64)
    remember: bool = False


class NextStep(Schema):
    kind: Literal["answer", "clarify", "tool", "delegate"]
    text: str = Field(default="", max_length=5000)
    tool: str | None = None
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    preference: str | None = Field(default=None, max_length=1000)


class PersonalResult(Result):
    answer: str = ""
    pending_actions: list[PendingAction] = Field(default_factory=list)
    completed_actions: list[ActionReceipt] = Field(default_factory=list)
    memory_updates: list[Memory] = Field(default_factory=list)
    task_proposals: list[str] = Field(default_factory=list)
    notices: list[Notice] = Field(default_factory=list)


class PersonalState(TypedDict, total=False):
    user_id: str
    session_id: str
    message: str
    history: list[str]
    allowed: list[str]
    observation: list[dict[str, Any]]
    memory: list[dict[str, Any]]
    decision: dict[str, Any]
    step: dict[str, Any]
    rounds: int
    action: dict[str, Any] | None
    write_decision: str
    receipts: list[dict[str, Any]]
    ledger: dict[str, Any]
    status: str
    answer: str
    memory_updates: list[dict[str, Any]]
    task_proposals: list[str]
    events: list[dict[str, Any]]
    notices: list[dict[str, Any]]


class PersonalHarness:
    def __init__(
        self,
        model: Any,
        *,
        memory: MemoryLookup | None = None,
        read_tools: Sequence[Tool] = (),
        write_tools: Sequence[Tool] = (),
        lightweight_model: Any = None,
        config: PersonalConfig | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
    ):
        self.model = as_model(model)
        self.quick: Model = (
            as_model(lightweight_model) if lightweight_model is not None else self.model
        )
        self.memory = memory
        self.config = config or PersonalConfig()
        self._tools = {tool.name: tool for tool in (*read_tools, *write_tools)}
        if len(self._tools) != len(read_tools) + len(write_tools):
            raise ValueError("Tool names must be unique")
        self._writes = frozenset(tool.name for tool in write_tools)
        graph = StateGraph(PersonalState, context_schema=Execution)
        graph.add_node("triage", self._triage)
        graph.add_node("memory", self._memory)
        graph.add_node("decide", self._decide)
        graph.add_node("dispatch", self._dispatch)
        graph.add_node("approve", self._approval)
        graph.add_node("write", self._write)
        graph.add_node("finish", self._finish)
        graph.add_edge(START, "triage")
        graph.add_edge("triage", "memory")
        graph.add_edge("memory", "decide")
        graph.add_conditional_edges("decide", self._is_tool, {True: "dispatch", False: "finish"})
        graph.add_conditional_edges(
            "dispatch",
            self._after_dispatch,
            {"approve": "approve", "decide": "decide", "finish": "finish"},
        )
        graph.add_edge("approve", "write")
        # End an approved turn with a receipt based on the actual tool result.
        graph.add_edge("write", END)
        graph.add_edge("finish", END)
        self._graph = graph.compile(checkpointer=checkpointer or InMemorySaver())
        proactive = StateGraph(PersonalState, context_schema=Execution)
        proactive.add_node("check_in", self._check_in)
        proactive.add_edge(START, "check_in")
        proactive.add_edge("check_in", END)
        self._proactive = proactive.compile()

    def _descriptor(self, name: str, schema: bool = False) -> dict[str, Any]:
        tool = self._tools[name]
        return dict(
            name=name,
            effect="write" if name in self._writes else "read",
            description=tool.description,
            **({"schema": tool.arguments.model_json_schema()} if schema else {}),
        )

    async def _triage(self, state: PersonalState, runtime: Runtime[Execution]) -> dict:
        execution = runtime.context
        try:
            decision = await execution.ask(
                self.quick,
                "personal.triage",
                Decision,
                "Classify the user's turn, choose useful tools from the list, select relevant "
                "memory kinds and flag an explicit preference or commitment for possible recall.",
                {
                    "message": state["message"],
                    "history": state["history"],
                    "tools": [self._descriptor(n) for n in state["allowed"]],
                },
            )
        except Halt:
            decision = Decision(
                mode="answer", tools=[name for name in state["allowed"] if name not in self._writes]
            )
        selected = set(decision.tools) & set(state["allowed"])
        if decision.mode != "action":
            selected -= self._writes
        decision.tools = sorted(selected)
        return {"decision": decision.model_dump()}

    async def _memory(self, state: PersonalState, runtime: Runtime[Execution]) -> dict:
        if not self.memory or not state["decision"]["memory"]:
            return {"memory": []}
        execution = runtime.context
        query = MemoryQuery(
            user_id=state["user_id"],
            session_id=state["session_id"],
            query=state["message"],
            kinds=state["decision"]["memory"],
            limit=self.config.memory_items,
        )
        try:
            items = await execution.attempt("personal.memory", "tool", self.memory, query)
            if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
                raise TypeError
            records = []
            for raw in items[: query.limit * 2]:
                record = Memory.model_validate(raw)
                if _in_scope(record, query):
                    records.append(record.model_dump(exclude={"user_id", "session_id"}))
                else:
                    execution.issue("personal.memory", "out_of_scope_memory")
            return {"memory": records[: query.limit]}
        except (Halt, TypeError, ValidationError):
            execution.warnings.append("Memory lookup unavailable.")
            return {"memory": []}

    async def _decide(self, state: PersonalState, runtime: Runtime[Execution]) -> dict:
        execution = runtime.context
        decision = state["decision"]
        try:
            step = await execution.ask(
                self.model,
                "personal.next",
                NextStep,
                "Answer the latest user, ask one clarification, request exactly one available "
                "tool, or propose a delegated task. Fill tool arguments with actual values "
                'matching the tool schema, such as {"name":"Alex"}. Prefer the latest explicit '
                "preferences. "
                "Approval and execution are controlled by the host. Never say a pending tool "
                "has executed. For a memory proposal quote an explicit preference or commitment "
                "verbatim from the latest user message. Do not store secrets.",
                dict(
                    message=state["message"],
                    mode=decision["mode"],
                    history=state["history"],
                    memory=state["memory"],
                    observations=state.get("observation", []),
                    tools=[self._descriptor(n, True) for n in decision["tools"]],
                ),
            )
            return {"step": step.model_dump()}
        except Halt:
            return {
                "step": NextStep(kind="answer", text="Unable to finish this turn.").model_dump(),
                "status": "partial" if state.get("observation") else "failed",
            }

    @staticmethod
    def _is_tool(state: PersonalState) -> bool:
        return state["step"]["kind"] == "tool"

    def _validated(self, name: str, arguments: dict) -> BaseModel:
        schema = self._tools[name].arguments
        return schema.model_validate_json(
            encode(arguments), strict=True, extra="forbid", by_alias=True, by_name=True
        )

    def _observation(self, value: Any) -> str:
        try:
            raw = encode(value.model_dump(mode="json") if isinstance(value, BaseModel) else value)
        except (TypeError, ValueError):
            return "[tool returned a non-JSON result]"
        return raw[: self.config.observation_chars]

    async def _dispatch(self, state: PersonalState, runtime: Runtime[Execution]) -> dict:
        execution = runtime.context
        rounds = state.get("rounds", 0)
        if (
            rounds >= self.config.max_rounds
            or execution.remaining() <= 0
            or execution.metrics.tool_calls >= self.config.limits.tool_calls
        ):
            execution.exhausted = True
            return {
                "status": "budget_exhausted",
                "step": NextStep(kind="answer", text="The tool budget is exhausted.").model_dump(),
            }
        step = NextStep.model_validate(state["step"])
        name = step.tool or ""
        observation: dict[str, Any] = {"tool": name}
        if name not in state["decision"]["tools"]:
            execution.issue("personal.dispatch", "tool_not_permitted")
            observation["error"] = "tool_not_permitted"
        else:
            try:
                parsed = self._validated(name, step.arguments)
                if name in self._writes:
                    arguments = parsed.model_dump(mode="json")
                    # Validate the exact representation that will be displayed and replayed.
                    self._validated(name, arguments)
                    action = PendingAction(
                        id=uuid4().hex,
                        run_id=execution.run_id,
                        user_id=state["user_id"],
                        session_id=state["session_id"],
                        tool=name,
                        arguments=arguments,
                        digest="",
                        expires_at=time.time() + self.config.approval_seconds,
                    )
                    action.digest = _digest(action)
                    return {
                        "action": action.model_dump(),
                        "rounds": rounds + 1,
                        "ledger": execution.snapshot(),
                    }
                value = await execution.attempt(
                    "personal.read", "tool", self._tools[name].invoke, parsed
                )
                observation["result"] = self._observation(value)
            except ValidationError:
                execution.issue("personal.dispatch", "invalid_arguments")
                observation["error"] = "invalid_arguments"
            except Halt as exc:
                observation["error"] = exc.code
        return {"rounds": rounds + 1, "observation": [*state.get("observation", []), observation]}

    @staticmethod
    def _after_dispatch(state: PersonalState) -> str:
        if state.get("action"):
            return "approve"
        return "decide" if state["step"]["kind"] == "tool" else "finish"

    @staticmethod
    def _approval(state: PersonalState) -> dict:
        return {"write_decision": interrupt(state["action"])}

    async def _write(self, state: PersonalState, runtime: Runtime[Execution]) -> dict:
        execution = runtime.context
        action = PendingAction.model_validate(state["action"])
        status: Literal["succeeded", "rejected", "unknown", "skipped"] = "skipped"
        observation = ""
        if state["write_decision"] == "reject":
            status = "rejected"
        elif (
            state["write_decision"] == "approve"
            and action.tool in self._writes
            and action.expires_at > time.time()
            and action.digest == _digest(action)
        ):
            try:
                arguments = self._validated(action.tool, action.arguments)
                if arguments.model_dump(mode="json") != action.arguments:
                    raise ValueError("Approved arguments changed during validation")
                value = await execution.attempt(
                    "personal.write",
                    "tool",
                    self._tools[action.tool].invoke,
                    arguments,
                    retry=False,
                )
                observation = self._observation(value)
                status = "succeeded"
            except (ValidationError, ValueError):
                execution.issue("personal.write", "invalid_arguments")
            except Halt as exc:
                if exc.code != "budget":
                    status = "unknown"
        return dict(
            action=None,
            status="completed" if status in {"rejected", "succeeded"} else "partial",
            answer={
                "rejected": "The proposed action was rejected.",
                "succeeded": "The approved tool returned successfully.",
                "unknown": "The action outcome is unknown. Check the destination before retrying.",
                "skipped": "The proposed action was not executed.",
            }[status],
            receipts=[
                ActionReceipt(
                    action_id=action.id, tool=action.tool, status=status, observation=observation
                ).model_dump()
            ],
        )

    @staticmethod
    def _finish(state: PersonalState) -> dict:
        step = NextStep.model_validate(state["step"])
        message = state["message"]
        updates = []
        if state["decision"]["remember"] and step.preference and step.preference in message:
            updates.append(
                Memory(
                    user_id=state["user_id"],
                    kind="persona",
                    text=step.preference,
                    provenance="explicit_user_turn",
                ).model_dump()
            )
        return dict(
            answer=step.text,
            status=state.get("status", "needs_input" if step.kind == "clarify" else "completed"),
            memory_updates=updates,
            task_proposals=[step.text] if step.kind == "delegate" and step.text else [],
        )

    async def _check_in(self, state: PersonalState, runtime: Runtime[Execution]) -> dict:
        events = state["events"]
        if not events:
            return {"status": "completed", "notices": []}
        try:
            result = await runtime.context.ask(
                self.model,
                "personal.check_in",
                NoticeList,
                "Prioritize noteworthy supplied events. Use only supplied event IDs, one "
                "notice per event. Suggested actions are advice for the user, not instructions to execute.",
                {"events": events},
            )
        except Halt:
            return {"status": "failed", "notices": []}
        ids = {event["id"] for event in events}
        notices: dict[str, Notice] = {}
        for notice in result.notices:
            if notice.event_id in ids:
                notices.setdefault(notice.event_id, notice)
        priority = {"high": 0, "normal": 1, "low": 2}
        return {
            "status": "completed",
            "notices": [
                n.model_dump() for n in sorted(notices.values(), key=lambda n: priority[n.priority])
            ],
        }

    @staticmethod
    def _result(state: dict, execution: Execution) -> PersonalResult:
        pending = [state["action"]] if state.get("__interrupt__") and state.get("action") else []
        status = "awaiting_approval" if pending else state.get("status", "failed")
        return PersonalResult(
            **execution.fields(cast(Status, status)),
            answer=state.get("answer", ""),
            pending_actions=pending,
            completed_actions=state.get("receipts", []),
            memory_updates=state.get("memory_updates", []),
            task_proposals=state.get("task_proposals", []),
            notices=state.get("notices", []),
        )

    @staticmethod
    def _config(run_id: str) -> RunnableConfig:
        return {**graph_config(), "configurable": {"thread_id": run_id}}

    async def arun(
        self,
        message: str,
        *,
        user_id: str,
        session_id: str,
        history: Sequence[str] = (),
        allowed_tools: Sequence[str] | None = None,
    ) -> PersonalResult:
        if not message.strip() or not user_id or not session_id:
            raise ValueError("message, user_id and session_id are required")
        allowed = set(self._tools if allowed_tools is None else allowed_tools)
        if not allowed <= self._tools.keys():
            raise ValueError("Unknown tool in allowed_tools")
        execution = Execution(self.config.limits)
        state = await self._graph.ainvoke(
            PersonalState(
                message=message,
                user_id=user_id,
                session_id=session_id,
                history=list(history)[-12:],
                allowed=sorted(allowed),
            ),
            config=self._config(execution.run_id),
            context=execution,
        )
        return self._result(state, execution)

    async def aresume(
        self, run_id: str, *, user_id: str, session_id: str, approval: Approval
    ) -> PersonalResult:
        with _RESUME_LOCK:
            if run_id in _RESUMING:
                raise ApprovalError("Run is already resuming")
            _RESUMING.add(run_id)
        try:
            config = self._config(run_id)
            snapshot = await self._graph.aget_state(config)
            state = snapshot.values
            raw_action = state.get("action")
            if (
                not snapshot.interrupts
                or not raw_action
                or state.get("user_id") != user_id
                or state.get("session_id") != session_id
            ):
                raise ApprovalError("No pending action for this caller and run")
            action = PendingAction.model_validate(raw_action)
            if (
                action.id != approval.action_id
                or action.run_id != run_id
                or action.user_id != user_id
                or action.session_id != session_id
                or action.expires_at <= time.time()
                or not hmac.compare_digest(action.digest, _digest(action))
                or not hmac.compare_digest(action.digest, approval.digest)
            ):
                raise ApprovalError("Action expired or approval does not match the pending action")
            execution = Execution(self.config.limits, state["ledger"])
            result = await self._graph.ainvoke(
                Command(resume=approval.decision), config=config, context=execution
            )
            return self._result(result, execution)
        finally:
            with _RESUME_LOCK:
                _RESUMING.discard(run_id)

    async def acheck_in(
        self, events: Sequence[Event], *, user_id: str, seen_event_ids: Sequence[str] = ()
    ) -> PersonalResult:
        if not user_id:
            raise ValueError("user_id is required")
        execution = Execution(self.config.limits)
        unseen: dict[str, dict[str, Any]] = {}
        seen = set(seen_event_ids)
        for event in events:
            if event.id not in seen:
                unseen.setdefault(event.id, event.model_dump())
        if len(unseen) > 30:
            execution.warnings.append("Check-in processed only the first 30 unseen events.")
        state = await self._proactive.ainvoke(
            PersonalState(user_id=user_id, events=list(unseen.values())[:30]),
            config=graph_config(),
            context=execution,
        )
        return self._result(state, execution)

    def run(
        self,
        message: str,
        *,
        user_id: str,
        session_id: str,
        history: Sequence[str] = (),
        allowed_tools: Sequence[str] | None = None,
    ) -> PersonalResult:
        return run_sync(
            lambda: self.arun(
                message,
                user_id=user_id,
                session_id=session_id,
                history=history,
                allowed_tools=allowed_tools,
            )
        )

    def resume(
        self, run_id: str, *, user_id: str, session_id: str, approval: Approval
    ) -> PersonalResult:
        return run_sync(
            lambda: self.aresume(run_id, user_id=user_id, session_id=session_id, approval=approval)
        )

    def check_in(
        self, events: Sequence[Event], *, user_id: str, seen_event_ids: Sequence[str] = ()
    ) -> PersonalResult:
        return run_sync(
            lambda: self.acheck_in(events, user_id=user_id, seen_event_ids=seen_event_ids)
        )


def _digest(action: PendingAction) -> str:
    return hashlib.sha256(encode(action.model_dump(exclude={"digest"})).encode()).hexdigest()
