"""Apply configured checks to one terminal result before the host publishes it."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from functools import wraps
from typing import Any, Literal

from ..runtime import run_sync

_ANSWER_FIELDS = ("answer", "draft", "final_answer", "reply", "messages")
_ORDER = {"extract": 0, "evidence": 1, "action": 2, "rubric": 3}


def _messages(value: Any) -> list[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def reply_units(draft: str) -> list[str]:
    # Formatted content is one unit so removing text cannot break markup.
    if re.search(r"[`*_~\[\]<>|]|(?m:^[ \t]*(?:[#>+-]|\d+[.)]\s))", draft):
        return [draft.strip()]
    return re.split(r"(?<=[.!?。！？])\s+", draft.strip())


@dataclass
class Reply:
    text: str
    state: Mapping[str, Any]
    fields: dict[str, Any]
    history: list[Any]
    answer_field: str | None
    action_text: str | None = None

    def read(self, key: str) -> Any:
        return self.fields.get(key, self.state.get(key))

    def write_field(self, key: str, value: Any) -> None:
        if key == self.answer_field or key in _ANSWER_FIELDS:
            raise ValueError("Select a result field distinct from the answer and messages")
        self.fields[key] = value

    @property
    def final_text(self) -> str:
        return self.text if self.action_text is None else self.action_text


@dataclass(frozen=True)
class Check:
    kind: Literal["extract", "evidence", "action", "rubric"]
    apply: Callable[[Reply], Awaitable[None]]
    input_field: str | None = None
    output_field: str | None = None


def attach_checks(target: Any, *checks: Check, answer: str | None = None) -> Any:
    """Attach independently configured checks and publish one checked reply."""
    kinds = {check.kind for check in checks}
    if not checks or len(kinds) != len(checks):
        raise ValueError("Supply at least one check and at most one of each kind")
    input_fields = {check.input_field for check in checks if check.input_field is not None}
    if any(
        check.output_field is not None
        and (check.output_field in input_fields or check.output_field == answer)
        for check in checks
    ):
        raise ValueError("A check result field cannot overwrite a check input or the answer")
    ordered = sorted(checks, key=lambda check: _ORDER[check.kind])
    if answer is not None and (not isinstance(answer, str) or not answer.strip()):
        raise ValueError("The answer field must be a nonblank string")
    check_text = kinds != {"extract"}

    async def run_checks(reply: Reply) -> None:
        for check in ordered:
            await check.apply(reply)

    async def apply(output: Any, agent_input: Any) -> Any:
        state = agent_input if isinstance(agent_input, Mapping) else {}
        if isinstance(output, str) and answer is None and "extract" not in kinds:
            reply = Reply(output, state, {}, [], None)
            await run_checks(reply)
            return reply.final_text
        if not isinstance(output, dict):
            raise TypeError("Expected a text reply or a dictionary containing the agent's output")
        if output.get("__interrupt__"):
            raise ValueError("Attach to the answer node of a graph that can pause")

        keys = [key for key in _ANSWER_FIELDS if key in output]
        key = answer or (keys[0] if len(keys) == 1 else None)
        fields = dict(output)
        if not check_text:
            await run_checks(Reply("", state, fields, [], key))
            return fields
        if key is None or key not in output:
            raise ValueError("Set answer= to the field containing the agent's reply")

        value = output[key]
        if isinstance(value, str):
            reply = Reply(value, state, fields, [], key)
            await run_checks(reply)
            fields[key] = reply.final_text
            return fields
        if key != "messages":
            raise TypeError("Expected a text answer or a LangGraph messages field")

        from langchain_core.messages import AIMessage, HumanMessage

        messages = _messages(value)
        if not messages or not isinstance(messages[-1], AIMessage):
            raise ValueError("Expected a terminal assistant message or tool call")
        message = messages[-1]

        def replace_message_text(text: str) -> None:
            if text == message.content:
                return
            updated = message.model_copy(update={"content": text})
            if isinstance(value, list):
                fields[key] = [*messages[:-1], updated]
            elif isinstance(value, tuple):
                fields[key] = (*messages[:-1], updated)
            else:
                fields[key] = updated

        if message.tool_calls:
            # Preserve tool requests without publishing or checkpointing their draft prose.
            replace_message_text("")
            return fields
        if not isinstance(message.content, str):
            raise TypeError("Map non-text assistant content to a text answer field")
        history = messages
        if not any(isinstance(item, HumanMessage) for item in messages):
            history = _messages(state.get("messages")) + messages
        reply = Reply(message.content, state, fields, history, key)
        await run_checks(reply)
        replace_message_text(reply.final_text)
        return fields

    def wrap(function: Callable[..., Any]) -> Callable[..., Any]:
        first = next(iter(inspect.signature(function).parameters), None)

        def input_value(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            if args:
                return args[0]
            return kwargs.get(first) if first is not None else None

        if inspect.iscoroutinefunction(function) or inspect.iscoroutinefunction(
            getattr(function, "__call__", None)
        ):

            @wraps(function)
            async def async_answer(*args: Any, **kwargs: Any) -> Any:
                return await apply(await function(*args, **kwargs), input_value(args, kwargs))

            return async_answer

        @wraps(function)
        def sync_answer(*args: Any, **kwargs: Any) -> Any:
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
