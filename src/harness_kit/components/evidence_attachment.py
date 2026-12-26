"""Apply evidence verdicts before a Python agent publishes its reply."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, TYPE_CHECKING

from ..runtime import Limits, as_model
from ._attachment import Check, Reply, attach_checks, reply_units
from .evidence import EvidenceClaim, EvidenceSource, acheck_evidence

if TYPE_CHECKING:
    from langchain_core.messages import ToolMessage

Source = EvidenceSource | Mapping[str, Any]
SourceParser = Callable[["ToolMessage"], Sequence[Source]]
_UNVERIFIED = "I couldn’t verify an answer from the available sources."
_PARTIAL = "I couldn’t verify every detail against the available sources."


def _source_records(value: Any) -> list[EvidenceSource]:
    if value is None:
        return []
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("Supply sources as a sequence of records with an id and text")
    return [EvidenceSource.model_validate(record) for record in value]


def _tool_sources(messages: list[Any], parsers: Mapping[str, SourceParser]) -> list[EvidenceSource]:
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    start = next(
        (i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], HumanMessage)),
        None,
    )
    if start is None:
        return []
    calls: dict[str, str | None] = {}
    results: dict[str, ToolMessage | None] = {}
    for message in messages[start + 1 :]:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call_id := call["id"]:
                    calls[call_id] = None if call_id in calls else call["name"]
        elif isinstance(message, ToolMessage) and message.tool_call_id in calls:
            call_id = message.tool_call_id
            results[call_id] = None if call_id in results else message

    sources: list[EvidenceSource] = []
    for result_id, result in results.items():
        name = calls[result_id]
        if result is None or name is None or name not in parsers or result.status != "success":
            continue
        if result.name and result.name != name:
            continue
        for record in _source_records(parsers[name](result)):
            # Excerpt IDs can repeat across calls to the same source tool.
            sources.append(record.model_copy(update={"id": f"T{len(sources) + 1}:{record.id}"}))
    return sources


def evidence_check(
    *,
    model: Any,
    sources: str | None = None,
    source_tools: Mapping[str, SourceParser] | None = None,
    limits: Limits | None = None,
) -> Check:
    """Configure an evidence check for attach_checks."""
    if sources is not None and (not isinstance(sources, str) or not sources.strip()):
        raise ValueError("The source field must be a nonblank string")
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
            for i, unit in enumerate(reply_units(draft), start=1)
        ]
        report = await acheck_evidence(claims=claims, sources=records, model=judge, limits=limits)
        supported = [item.text for item in report.verdicts if item.verdict == "supported"]
        if report.status == "completed" and len(supported) == len(claims):
            return draft
        if supported:
            return " ".join(supported) + "\n\n" + _PARTIAL
        return _UNVERIFIED

    async def apply(reply: Reply) -> None:
        records = _source_records(reply.read(source_field))
        if parsers and reply.history:
            records += _tool_sources(reply.history, parsers)
        reply.text = await correct(reply.text, records)

    return Check("evidence", apply, input_field=source_field)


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
    if answer is not None and answer == sources:
        raise ValueError("Answer and source fields must be distinct")
    check = evidence_check(model=model, sources=sources, source_tools=source_tools, limits=limits)
    return attach_checks(target, check, answer=answer)
