"""Extract typed data with exact offsets into the original document."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Generic, TypeVar, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field, JsonValue, SerializeAsAny, TypeAdapter, ValidationError

from .runtime import (
    Execution,
    Halt,
    Limits,
    Result,
    Schema,
    as_model,
    encode,
    graph_config,
    run_sync,
)

Data = TypeVar("Data", bound=BaseModel)


class ExtractionConfig(Schema):
    limits: Limits = Limits(model_calls=12, tool_calls=0, seconds=90)
    chunk_chars: int = Field(default=4500, ge=32, le=30_000)
    overlap_chars: int = Field(default=450, ge=0)
    max_chunks: int = Field(default=8, ge=1, le=100)
    concurrency: int = Field(default=2, ge=1, le=16)
    repair: bool = True


class Document(Schema):
    text: str
    id: str = "document"


class Span(Schema):
    quote: str = Field(min_length=1, max_length=2000)
    start: int = Field(ge=0)
    end: int = Field(ge=1)


class Candidate(Schema):
    field: str
    value: JsonValue
    quote: str = Field(min_length=1, max_length=2000)
    offset: int | None = Field(default=None, ge=0)


class Candidates(Schema):
    fields: list[Candidate] = Field(max_length=100)


class ExtractionResult(Result, Generic[Data]):
    document_id: str
    data: SerializeAsAny[Data] | None = None
    partial_data: dict[str, Any] = Field(default_factory=dict)
    evidence: dict[str, list[Span]] = Field(default_factory=dict)
    conflicts: dict[str, list[JsonValue]] = Field(default_factory=dict)
    missing_fields: list[str] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    covered_chars: int = 0


@dataclass
class Located:
    value: JsonValue
    span: Span


class ExtractionState(TypedDict, total=False):
    document: Document
    schema: type[BaseModel]
    chunks: list[tuple[int, str]]
    successful: list[tuple[int, str]]
    candidates: dict[str, list[Located]]
    fields: dict[str, Any]
    conflicts: dict[str, list[JsonValue]]
    evidence: dict[str, list[Span]]
    invalid: list[str]
    missing: list[str]
    data: BaseModel | None


def _validated_candidates(
    schema: type[BaseModel], name: str, items: list[Located]
) -> list[tuple[str, Located, Any]]:
    adapter: TypeAdapter[Any] = TypeAdapter(schema.model_fields[name].rebuild_annotation())
    aligned = []
    for item in items:
        try:
            value = adapter.validate_json(encode(item.value), strict=True)
        except ValidationError:
            continue
        key = encode(adapter.dump_python(value, mode="json"))
        aligned.append((key, item, value))
    return aligned


def _document_for(text: str | Document, schema: type[BaseModel]) -> Document:
    if not isinstance(schema, type) or not issubclass(schema, BaseModel):
        raise TypeError("schema must be a Pydantic model class")
    document = text if isinstance(text, Document) else Document(text=text)
    if not document.text.strip():
        raise ValueError("document must be nonempty")
    return document


def _covered_chars(windows: list[tuple[int, str]]) -> int:
    covered = end = 0
    for start, chunk in sorted(windows):
        new_end = start + len(chunk)
        covered += max(0, new_end - max(start, end))
        end = max(end, new_end)
    return covered


class _ExtractionStages:
    def __init__(self, model: Any, config: ExtractionConfig | None = None):
        self.model = as_model(model)
        self.config = config or ExtractionConfig()
        if self.config.overlap_chars >= self.config.chunk_chars:
            raise ValueError("overlap_chars must be smaller than chunk_chars")

    def _chunk(self, state: ExtractionState) -> dict:
        text = state["document"].text
        step = self.config.chunk_chars - self.config.overlap_chars
        chunks = []
        for i in range(self.config.max_chunks):
            start = i * step
            if start >= len(text):
                break
            chunks.append((start, text[start : start + self.config.chunk_chars]))
            if start + self.config.chunk_chars >= len(text):
                break
        return {"chunks": chunks}

    async def _read(
        self,
        state: ExtractionState,
        execution: Execution,
        stage: str,
        windows: list[tuple[int, str]],
        targets: list[str] | None = None,
    ) -> tuple[dict[str, list[Located]], list[tuple[int, str]]]:
        semaphore = asyncio.Semaphore(self.config.concurrency)
        schema = state["schema"].model_json_schema(by_alias=False)

        async def extract(start: int, chunk: str) -> tuple[list[Candidate], bool]:
            async with semaphore:
                try:
                    result = await execution.ask(
                        self.model,
                        stage,
                        Candidates,
                        "Extract independently supported top-level fields matching the target "
                        "schema. Use field names as written. Return the actual value, such as "
                        '42 for an integer or "Alex" for a string. For nested objects or arrays, '
                        "return a complete value only when the quote supports all of it. "
                        "Provide a verbatim quote and its chunk-local character offset. "
                        "Omit fields with insufficient evidence. Keep different candidates "
                        "separate. When target_fields is present, extract only those fields.",
                        {"schema": schema, "text": chunk, "target_fields": targets},
                    )
                    return result.fields, True
                except Halt:
                    return [], False

        outputs = await asyncio.gather(*(extract(*window) for window in windows))
        candidates: dict[str, list[Located]] = {}
        succeeded = []
        for (start, chunk), (items, success) in zip(windows, outputs, strict=True):
            if success:
                succeeded.append((start, chunk))
            for item in items:
                if item.field not in state["schema"].model_fields or (
                    targets is not None and item.field not in targets
                ):
                    execution.issue(stage, "unexpected_field")
                    continue
                offset = item.offset
                if offset is None or chunk[offset : offset + len(item.quote)] != item.quote:
                    offset = None
                    found = chunk.find(item.quote)
                    if found >= 0 and chunk.find(item.quote, found + 1) < 0:
                        offset = found
                if (
                    offset is None
                    or not item.quote.strip()
                    or chunk[offset : offset + len(item.quote)] != item.quote
                ):
                    execution.issue(stage, "invalid_source_span")
                    continue
                span = Span(
                    quote=item.quote, start=start + offset, end=start + offset + len(item.quote)
                )
                candidates.setdefault(item.field, []).append(Located(item.value, span))
        return candidates, succeeded

    async def _extract(self, state: ExtractionState, runtime: Runtime[Execution]) -> dict:
        candidates, succeeded = await self._read(
            state, runtime.context, "extraction.extract", state["chunks"]
        )
        return {"candidates": candidates, "successful": succeeded}

    def _merge(self, state: ExtractionState) -> dict:
        schema = state["schema"]
        fields: dict[str, Any] = {}
        conflicts = {}
        evidence = {}
        invalid = []
        for name, items in state["candidates"].items():
            aligned = _validated_candidates(schema, name, items)
            spans = {(item.span.start, item.span.end): item.span for _, item, _ in aligned}
            valid: dict[str, tuple[Located, Any]] = {}
            for key, item, value in aligned:
                valid.setdefault(key, (item, value))
            if len(valid) == 1:
                fields[name] = next(iter(valid.values()))[1]
            elif len(valid) > 1:
                conflicts[name] = [item.value for item, _ in valid.values()]
            else:
                invalid.append(name)
            if spans:
                evidence[name] = sorted(spans.values(), key=lambda span: span.start)
        missing = [
            name
            for name, field in schema.model_fields.items()
            if field.is_required() and name not in fields
        ]
        data = None
        if not (missing or conflicts or invalid):
            try:
                data = schema.model_validate(fields, strict=True, by_name=True)
            except ValidationError as exc:
                locations = {str(err["loc"][0]) if err["loc"] else "$" for err in exc.errors()}
                invalid.extend(sorted(locations))
                for name in locations:
                    fields.pop(name, None)
                if "$" in locations:
                    fields.clear()
        return dict(
            fields=fields,
            conflicts=conflicts,
            evidence=evidence,
            invalid=invalid,
            missing=missing,
            data=data,
        )

    def _should_repair(self, state: ExtractionState) -> bool:
        return self.config.repair and bool(state["missing"] or state["invalid"])

    async def _repair(self, state: ExtractionState, runtime: Runtime[Execution]) -> dict:
        targets = sorted(
            (set(state["missing"]) | set(state["invalid"])) - state["conflicts"].keys()
        )
        if "$" in targets:
            targets = sorted(state["schema"].model_fields)
        return await self._repair_fields(state, runtime.context, targets)

    async def _repair_fields(
        self, state: ExtractionState, execution: Execution, targets: list[str], *, reserve: int = 0
    ) -> dict:
        if not targets:
            return {}
        remaining = self.config.limits.model_calls - execution.metrics.model_calls
        if remaining <= reserve:
            if remaining <= 0:
                execution.exhausted = True
            return {}
        windows = state["chunks"]
        failed = [window for window in windows if window not in state["successful"]]
        windows = failed + [window for window in windows if window not in failed]
        candidates, succeeded = await self._read(
            state, execution, "extraction.repair", windows[: remaining - reserve], targets
        )
        merged = {name: items[:] for name, items in state["candidates"].items()}
        for name, items in candidates.items():
            merged.setdefault(name, []).extend(items)
        # A targeted repair cannot establish complete coverage for all fields.
        return {
            "candidates": merged,
            "successful": state["successful"]
            + [
                window
                for window in succeeded
                if window not in state["successful"]
                and set(targets) == set(state["schema"].model_fields)
            ],
        }


class ExtractionHarness(_ExtractionStages):
    def __init__(self, model: Any, config: ExtractionConfig | None = None):
        super().__init__(model, config)
        graph = StateGraph(ExtractionState, context_schema=Execution)
        graph.add_node("chunk", self._chunk)
        graph.add_node("extract", self._extract)
        graph.add_node("merge", self._merge)
        graph.add_node("repair", self._repair)
        graph.add_node("revalidate", self._merge)
        graph.add_edge(START, "chunk")
        graph.add_edge("chunk", "extract")
        graph.add_edge("extract", "merge")
        graph.add_conditional_edges("merge", self._should_repair, {True: "repair", False: END})
        graph.add_edge("repair", "revalidate")
        graph.add_edge("revalidate", END)
        self._graph = graph.compile()

    async def arun(self, *, text: str | Document, schema: type[Data]) -> ExtractionResult[Data]:
        document = _document_for(text, schema)
        execution = Execution(self.config.limits)
        state = await self._graph.ainvoke(
            ExtractionState(document=document, schema=schema),
            config=graph_config(),
            context=execution,
        )
        covered = _covered_chars(state["successful"])
        complete = (
            state["data"] is not None and covered == len(document.text) and not execution.exhausted
        )
        if covered < len(document.text):
            execution.warnings.append(
                "Some document characters were outside successful extraction windows."
            )
        return ExtractionResult[Data](
            **execution.fields("completed" if complete else "partial"),
            document_id=document.id,
            data=cast(Data, state["data"]) if complete else None,
            partial_data=state["fields"],
            evidence=state["evidence"],
            conflicts=state["conflicts"],
            missing_fields=state["missing"],
            validation_errors=state["invalid"],
            covered_chars=covered,
        )

    def run(self, *, text: str | Document, schema: type[Data]) -> ExtractionResult[Data]:
        return run_sync(lambda: self.arun(text=text, schema=schema))
