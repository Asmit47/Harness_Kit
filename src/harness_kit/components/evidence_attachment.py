"""Apply evidence verdicts before a Python agent publishes its reply."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from typing import Any, TYPE_CHECKING

from ..runtime import Limits, as_model, run_sync
from .evidence import EvidenceClaim, EvidenceSource, acheck_evidence

if TYPE_CHECKING:
    from langchain_core.messages import ToolMessage

Source = EvidenceSource | Mapping[str, Any]
SourceParser = Callable[["ToolMessage"], Sequence[Source]]
_ANSWER_FIELDS = ("answer", "draft", "final_answer", "reply", "messages")
_UNVERIFIED = "I couldn’t verify an answer from the available sources."
_PARTIAL = "I couldn’t verify every detail against the available sources."


def _source_records(value: Any) -> list[EvidenceSource]:
    if value is None:
        return []
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("Supply sources as a sequence of records with an id and text")
    return [EvidenceSource.model_validate(record) for record in value]


def _messages(value: Any) -> list[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _tool_sources(messages: list[Any], parsers: Mapping[str, SourceParser]) -> list[EvidenceSource]:
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    start = next(
        (i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], HumanMessage)),
        None,
    )
    if start is None:
        return []
    calls: dict[str, str] = {}
    sources: list[EvidenceSource] = []
    for message in messages[start + 1 :]:
        if isinstance(message, AIMessage):
            calls.update({call["id"]: call["name"] for call in message.tool_calls if call["id"]})
        if isinstance(message, ToolMessage):
            name = calls.get(message.tool_call_id)
            if name is None or name not in parsers or message.status != "success":
                continue
            if message.name and message.name != name:
                continue
            for record in _source_records(parsers[name](message)):
                # Excerpt IDs can repeat across calls to the same source tool.
                sources.append(record.model_copy(update={"id": f"T{len(sources) + 1}:{record.id}"}))
    return sources


def _reply_units(draft: str) -> list[str]:
    # Treat formatted content as one unit so removing text cannot break markup.
    if re.search(r"[`*_~\[\]<>|]|(?m:^[ \t]*(?:[#>+-]|\d+[.)]\s))", draft):
        return [draft.strip()]
    return re.split(r"(?<=[.!?。！？])\s+", draft.strip())


def attach_evidence(
    target: Any,
    *,
    model: Any,
    answer: str | None = None,
    sources: str | None = None,
    source_tools: Mapping[str, SourceParser] | None = None,
    limits: Limits | None = None,
) -> Any:
    """Wrap a Python function, LangGraph node or stateless compiled graph."""
    if any(
        key is not None and (not isinstance(key, str) or not key.strip())
        for key in (answer, sources)
    ):
        raise ValueError("Answer and source fields must be nonblank strings")
    if answer is not None and answer == sources:
        raise ValueError("Answer and source fields must be distinct")
    source_field = "sources" if sources is None else sources
    parsers = dict(source_tools or {})
    if any(not name or not callable(parser) for name, parser in parsers.items()):
        raise ValueError("Provide a callable parser for each trusted source tool")
    judge = as_model(model)

    async def correct(draft: str, records: list[EvidenceSource]) -> str:
        if not draft.strip():
            return draft
        if not records:
            return _UNVERIFIED
        # Verify full units. Claim discovery alone can miss a statement in the draft.
        claims = [
            EvidenceClaim(id=f"C{i}", text=unit)
            for i, unit in enumerate(_reply_units(draft), start=1)
        ]
        report = await acheck_evidence(claims=claims, sources=records, model=judge, limits=limits)
        supported = [item.text for item in report.verdicts if item.verdict == "supported"]
        if report.status == "completed" and len(supported) == len(claims):
            return draft
        if supported:
            return " ".join(supported) + "\n\n" + _PARTIAL
        return _UNVERIFIED

    async def apply(output: Any, agent_input: Any) -> Any:
        state = agent_input if isinstance(agent_input, Mapping) else {}
        fields = output if isinstance(output, Mapping) else {}
        if fields.get("__interrupt__"):
            raise ValueError("Attach to the answer node of a graph that can pause")

        def records() -> list[EvidenceSource]:
            return _source_records(fields.get(source_field, state.get(source_field)))

        if isinstance(output, str) and answer is None:
            return await correct(output, records())
        if not isinstance(output, dict):
            raise TypeError("Expected a text reply or a dictionary containing an answer")
        keys = [key for key in _ANSWER_FIELDS if key in fields]
        key = answer or (keys[0] if len(keys) == 1 else None)
        if key is None or key not in fields:
            raise ValueError("Set answer= to the field containing the agent's reply")
        value = fields[key]
        if isinstance(value, str):
            return {**output, key: await correct(value, records())}
        if key != "messages":
            raise TypeError("Expected a text answer or a LangGraph messages field")

        from langchain_core.messages import AIMessage, HumanMessage

        messages = _messages(value)
        if not messages or not isinstance(messages[-1], AIMessage):
            raise ValueError("Expected a terminal assistant message or tool call")
        message = messages[-1]
        if message.tool_calls or message.invalid_tool_calls:
            return output
        if not isinstance(message.content, str):
            raise TypeError("Map non-text assistant content to a text answer field")
        evidence = records()
        if parsers:
            history = messages
            if not any(isinstance(item, HumanMessage) for item in messages):
                history = _messages(state.get("messages")) + messages
            evidence += _tool_sources(history, parsers)
        revised = await correct(message.content, evidence)
        if revised == message.content:
            return output
        updated = message.model_copy(update={"content": revised})
        if isinstance(value, list):
            return {**output, key: [*messages[:-1], updated]}
        if isinstance(value, tuple):
            return {**output, key: (*messages[:-1], updated)}
        return {**output, key: updated}

    def wrap(function: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(function)
        first = next(iter(signature.parameters), None)

        def input_value(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            return args[0] if args else kwargs.get(first) if first is not None else None

        if inspect.iscoroutinefunction(function) or inspect.iscoroutinefunction(
            getattr(function, "__call__", None)
        ):

            @wraps(function)
            async def async_answer(*args: Any, **kwargs: Any) -> Any:
                output = await function(*args, **kwargs)
                return await apply(output, input_value(args, kwargs))

            return async_answer

        @wraps(function)
        def sync_answer(*args: Any, **kwargs: Any) -> Any:
            # Validate the sync entry point before causing any host side effects.
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                output = function(*args, **kwargs)
            else:
                raise RuntimeError("Use an async agent inside a running event loop")
            if inspect.isawaitable(output):
                if inspect.iscoroutine(output):
                    output.close()
                raise TypeError("Declare the agent as an async function")
            return run_sync(lambda: apply(output, input_value(args, kwargs)))

        return sync_answer

    if callable(getattr(target, "invoke", None)) and callable(getattr(target, "ainvoke", None)):
        if getattr(target, "checkpointer", None) not in (None, False):
            raise ValueError("Attach to the answer node before compiling a graph that saves state")
        return _FinalGraph(wrap(target.invoke), wrap(target.ainvoke))
    if not callable(target):
        raise TypeError("Expected a Python callable or compiled LangGraph agent")
    return wrap(target)


class _FinalGraph:
    """Expose final-value invocation without publishing unchecked stream modes."""

    def __init__(self, invoke: Callable[..., Any], ainvoke: Callable[..., Any]) -> None:
        self._invoke = invoke
        self._ainvoke = ainvoke

    @staticmethod
    def _validate_options(kwargs: Mapping[str, Any]) -> None:
        if (
            kwargs.get("stream_mode", "values") != "values"
            or kwargs.get("print_mode")
            or kwargs.get("version", "v1") != "v1"
            or kwargs.get("interrupt_before")
            or kwargs.get("interrupt_after")
        ):
            raise ValueError("Use final-value invocation or attach to the answer node")

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        self._validate_options(kwargs)
        return self._invoke(*args, **kwargs)

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        self._validate_options(kwargs)
        return await self._ainvoke(*args, **kwargs)
