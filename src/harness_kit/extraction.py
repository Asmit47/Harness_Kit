"""LangGraph workflow for extracting typed data with verifiable source offsets."""

from __future__ import annotations

from typing import Any, cast

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from ._extraction import (
    Candidate as Candidate,
    Candidates as Candidates,
    Data as Data,
    Document as Document,
    ExtractionConfig as ExtractionConfig,
    ExtractionResult as ExtractionResult,
    ExtractionState as ExtractionState,
    Located as Located,
    Span as Span,
    _ExtractionStages,
    _covered_chars,
    _document_for,
)
from .runtime import Execution, graph_config, run_sync


class ExtractionHarness(_ExtractionStages):
    def __init__(self, model: Any, config: ExtractionConfig | None = None):
        super().__init__(model, config)
        graph = StateGraph(ExtractionState, context_schema=Execution)
        graph.add_node("chunk", self._chunk)
        graph.add_node("extract", self._extract_node)
        graph.add_node("merge", self._merge)
        graph.add_node("repair", self._repair_node)
        graph.add_node("revalidate", self._merge)
        graph.add_edge(START, "chunk")
        graph.add_edge("chunk", "extract")
        graph.add_edge("extract", "merge")
        graph.add_conditional_edges("merge", self._should_repair, {True: "repair", False: END})
        graph.add_edge("repair", "revalidate")
        graph.add_edge("revalidate", END)
        self._graph = graph.compile()

    async def _extract_node(self, state: ExtractionState, runtime: Runtime[Execution]) -> dict:
        return await self._extract(state, runtime.context)

    async def _repair_node(self, state: ExtractionState, runtime: Runtime[Execution]) -> dict:
        return await self._repair(state, runtime.context)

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
