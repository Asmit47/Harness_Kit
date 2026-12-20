"""Extract typed values and check whether their exact spans support them."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, cast

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import Field, JsonValue, StringConstraints, TypeAdapter

from ..extraction import (
    Data,
    Document,
    ExtractionConfig,
    ExtractionResult,
    ExtractionState,
    Located,
    Span,
    _covered_chars,
    _document_for,
    _ExtractionStages,
    _validated_candidates,
)
from ..runtime import Execution, Halt, Limits, Schema, encode, graph_config, run_sync
from .evidence import _judge_evidence

_Verdict = Literal["supported", "unsupported", "uncertain"]
_Nonblank = Annotated[str, StringConstraints(pattern=r"\S")]
_STAGE = "extraction.verify"
_PairKey = tuple[str, str, int, int]


class FieldEvidenceDecision(Schema):
    field: str
    value: JsonValue
    span: Span
    verdict: _Verdict
    reason: _Nonblank


class ExtractAndCheckResult(ExtractionResult[Data]):
    decisions: list[FieldEvidenceDecision] = Field(default_factory=list)


class _Check(Schema):
    field: str
    value: JsonValue
    span: Span

    def key(self) -> _PairKey:
        return self.field, encode(self.value), self.span.start, self.span.end


class _Decision(Schema):
    index: int = Field(ge=0)
    verdict: _Verdict
    reason: _Nonblank


class _Decisions(Schema):
    decisions: list[_Decision]


class _State(ExtractionState, total=False):
    decisions: list[FieldEvidenceDecision]
    targets: list[str]


class _CheckedExtraction(_ExtractionStages):
    def __init__(self, model: Any, config: ExtractionConfig):
        super().__init__(model, config)
        graph = StateGraph(_State, context_schema=Execution)
        graph.add_node("chunk", self._chunk)
        graph.add_node("extract", self._extract)
        graph.add_node("check", self._check)
        graph.add_node("repair", self._repair_checked)
        graph.add_node("recheck", self._check)
        graph.add_edge(START, "chunk")
        graph.add_edge("chunk", "extract")
        graph.add_edge("extract", "check")
        graph.add_conditional_edges(
            "check", self._should_repair_checked, {True: "repair", False: END}
        )
        graph.add_edge("repair", "recheck")
        graph.add_edge("recheck", END)
        self.graph = graph.compile()

    async def _judge(
        self, state: _State, execution: Execution, checks: list[_Check]
    ) -> list[FieldEvidenceDecision]:
        try:
            output = await _judge_evidence(
                execution,
                self.model,
                _STAGE,
                _Decisions,
                focus="Independently verify that each supported field value is ",
                directions=(
                    "Judge each indexed field/value/span separately against the verbatim "
                    "span. The quote must establish the named field and the entire value, "
                    "including every item in a nested object or array and any qualifiers. "
                    "Return one decision per index. Use unsupported when the value "
                    "is absent, refers to a different field, or contradicts the quote. "
                    "Use uncertain when the span is ambiguous or requires additional context."
                ),
                data={
                    "schema": state["schema"].model_json_schema(by_alias=False),
                    "checks": [{"index": i, **item.model_dump()} for i, item in enumerate(checks)],
                },
            )
        except Halt:
            return [
                FieldEvidenceDecision(
                    **item.model_dump(),
                    verdict="uncertain",
                    reason="Verification could not finish.",
                )
                for item in checks
            ]
        rows: list[list[_Decision]] = [[] for _ in checks]
        for item in output.decisions:
            if item.index >= len(rows):
                execution.issue(_STAGE, "unknown_decision_index")
            else:
                rows[item.index].append(item)
        decisions = []
        for check, matches in zip(checks, rows, strict=True):
            if len(matches) != 1:
                execution.issue(_STAGE, "duplicate_decision" if matches else "missing_decision")
                decisions.append(
                    FieldEvidenceDecision(
                        **check.model_dump(),
                        verdict="uncertain",
                        reason="No unique decision was returned.",
                    )
                )
                continue
            row = matches[0]
            decisions.append(
                FieldEvidenceDecision(**check.model_dump(), verdict=row.verdict, reason=row.reason)
            )
        return decisions

    async def _check(self, state: _State, runtime: Runtime[Execution]) -> dict[str, Any]:
        execution = runtime.context
        decisions = {
            (item.field, encode(item.value), item.span.start, item.span.end): item
            for item in state.get("decisions", [])
        }
        resolved: dict[str, list[tuple[Located, _PairKey]]] = {}
        checks: dict[_PairKey, _Check] = {}
        for name, items in state["candidates"].items():
            aligned = _validated_candidates(state["schema"], name, items)
            if len({key for key, _, _ in aligned}) != 1:
                # Preserve strict validation failures and conflicts for the shared merge.
                continue
            resolved[name] = []
            for key, candidate, _ in aligned:
                pair = _Check(field=name, value=json.loads(key), span=candidate.span)
                identity = pair.key()
                resolved[name].append((candidate, identity))
                if identity not in decisions:
                    checks[identity] = pair

        if checks:
            judged = await self._judge(state, execution, list(checks.values()))
            decisions.update(zip(checks, judged, strict=True))

        retained: dict[str, list[Located]] = dict(state["candidates"])
        supported_values = {}
        unchecked = set()
        inconclusive = set()
        for name, entries in resolved.items():
            supported = [
                (candidate, identity[1])
                for candidate, identity in entries
                if decisions[identity].verdict == "supported"
            ]
            if supported:
                retained[name] = [candidate for candidate, _ in supported]
                supported_values[name] = supported[0][1]
            else:
                retained.pop(name)
                unchecked.add(name)
                if any(decisions[identity].verdict == "uncertain" for _, identity in entries):
                    inconclusive.add(name)

        summary = self._merge(ExtractionState(schema=state["schema"], candidates=retained))
        targets = (
            (set(summary["missing"]) | set(summary["invalid"]) | unchecked)
            - inconclusive
            - summary["conflicts"].keys()
            - {"$"}
        )
        changed = _changed_fields(state, summary, supported_values)
        if changed:
            execution.issue(_STAGE, "schema_changed_checked_value")
            summary["data"] = None
            summary["invalid"] = sorted(set(summary["invalid"]) | changed)
            for name in sorted(changed):
                summary["fields"].pop(name)
                if state["schema"].model_fields[name].is_required():
                    summary["missing"].append(name)
        return {
            **summary,
            "candidates": retained,
            "decisions": list(decisions.values()),
            "targets": sorted(targets),
        }

    def _should_repair_checked(self, state: _State) -> bool:
        return self.config.repair and bool(state["targets"])

    async def _repair_checked(self, state: _State, runtime: Runtime[Execution]) -> dict[str, Any]:
        return await self._repair_fields(state, runtime.context, state["targets"], reserve=1)


def _changed_fields(
    state: _State, summary: dict[str, Any], supported_values: dict[str, str]
) -> set[str]:
    changed = set()
    parsed = summary["data"]
    for name, value in summary["fields"].items():
        adapter: TypeAdapter[Any] = TypeAdapter(
            state["schema"].model_fields[name].rebuild_annotation()
        )
        expected = supported_values.get(name)
        if encode(adapter.dump_python(value, mode="json")) != expected:
            changed.add(name)
        elif parsed is not None and (
            not hasattr(parsed, name)
            or encode(adapter.dump_python(getattr(parsed, name), mode="json")) != expected
        ):
            changed.add(name)
    return changed


async def aextract_and_check(
    *,
    text: str | Document,
    schema: type[Data],
    model: Any,
    config: ExtractionConfig | None = None,
    limits: Limits | None = None,
) -> ExtractAndCheckResult[Data]:
    """Invoke the bounded extraction, verification and optional repair subgraph."""
    document = _document_for(text, schema)
    config = config or ExtractionConfig()
    if limits is not None:
        config = config.model_copy(update={"limits": limits})
    checker = _CheckedExtraction(model, config)
    execution = Execution(config.limits)
    state = await checker.graph.ainvoke(
        _State(document=document, schema=schema), config=graph_config(), context=execution
    )
    covered = _covered_chars(state["successful"])
    complete = (
        state["data"] is not None and covered == len(document.text) and not execution.exhausted
    )
    if covered < len(document.text):
        execution.warnings.append(
            "Some document characters were outside successful extraction windows."
        )
    stored = state["evidence"]
    evidence = {name: spans for name, spans in stored.items() if name in state["fields"]}
    return ExtractAndCheckResult[Data](
        **execution.fields("completed" if complete else "partial"),
        document_id=document.id,
        data=cast(Data, state["data"]) if complete else None,
        partial_data=state["fields"],
        evidence=evidence,
        decisions=state["decisions"],
        conflicts=state["conflicts"],
        missing_fields=state["missing"],
        validation_errors=state["invalid"],
        covered_chars=covered,
    )


def extract_and_check(
    *,
    text: str | Document,
    schema: type[Data],
    model: Any,
    config: ExtractionConfig | None = None,
    limits: Limits | None = None,
) -> ExtractAndCheckResult[Data]:
    """Run the component synchronously. Use aextract_and_check inside an event loop."""
    return run_sync(
        lambda: aextract_and_check(
            text=text, schema=schema, model=model, config=config, limits=limits
        )
    )
