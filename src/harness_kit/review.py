"""Rubric-based review with bounded and rechecked revisions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import Field

from ._rubric import (
    Evaluation as Evaluation,
    Finding as Finding,
    Validator as Validator,
    evaluate_rubric,
    validate_rubric,
)
from .runtime import Execution, Halt, Limits, Result, Schema, as_model, graph_config, run_sync


class ReviewConfig(Schema):
    limits: Limits = Limits(model_calls=6, tool_calls=8, seconds=60)
    max_revisions: int = Field(default=2, ge=0, le=20)


class Revision(Schema):
    artifact: str = Field(min_length=1)


class ReviewResult(Result):
    original_artifact: str
    revised_artifact: str
    findings: list[Finding] = Field(default_factory=list)
    evaluated: bool = False
    revisions_attempted: int = 0


class ReviewState(TypedDict, total=False):
    original: str
    candidate: str
    criteria: list[str]
    protected: list[str]
    revise: bool
    attempts: int
    seen: list[str]
    best: str
    findings: list[Finding]
    checked: bool
    stop: bool


class ReviewHarness:
    def __init__(
        self,
        model: Any,
        *,
        evaluator: Any = None,
        validators: Sequence[Validator] = (),
        config: ReviewConfig | None = None,
    ):
        self.model = as_model(model)
        self.evaluator = self.model if evaluator is None else as_model(evaluator)
        self.validators = tuple(validators)
        self.config = config or ReviewConfig()
        graph = StateGraph(ReviewState, context_schema=Execution)
        graph.add_node("evaluate", self._evaluate)
        graph.add_node("revise", self._revise)
        graph.add_edge(START, "evaluate")
        graph.add_conditional_edges("evaluate", self._should_revise, {True: "revise", False: END})
        graph.add_conditional_edges(
            "revise", lambda s: not s.get("stop"), {True: "evaluate", False: END}
        )
        self._graph = graph.compile()

    async def _evaluate(self, state: ReviewState, runtime: Runtime[Execution]) -> dict:
        execution = runtime.context
        candidate = state["candidate"]
        criteria = state["criteria"]
        findings, _, checked = await evaluate_rubric(
            candidate, criteria, self.evaluator, self.validators, execution
        )
        if not state.get("checked"):
            return dict(best=candidate, findings=findings, checked=checked, stop=not checked)
        if not checked:
            return {"stop": True}
        old = state["findings"]

        def blocking_findings(items: list[Finding]) -> set[tuple[int, str]]:
            return {
                (item.criterion, " ".join(item.message.casefold().split()))
                for item in items
                if item.severity == "blocking"
            }

        def score(items: list[Finding]) -> tuple[int, int]:
            return sum(item.severity == "blocking" for item in items), len(items)

        if blocking_findings(findings) - blocking_findings(old) or score(findings) >= score(old):
            execution.warnings.append("Revision did not improve the rubric without regression.")
            return {"stop": True}
        return dict(best=candidate, findings=findings, checked=True)

    def _should_revise(self, state: ReviewState) -> bool:
        return bool(
            not state.get("stop")
            and state["revise"]
            and state["findings"]
            and state["attempts"] < self.config.max_revisions
        )

    async def _revise(self, state: ReviewState, runtime: Runtime[Execution]) -> dict:
        execution = runtime.context
        attempts = state["attempts"] + 1
        try:
            revision = await execution.ask(
                self.model,
                "review.revise",
                Revision,
                "Fix the documented findings. Preserve protected substrings exactly and avoid "
                "unrelated changes. Return the entire revised artifact.",
                dict(
                    artifact=state["best"],
                    criteria=state["criteria"],
                    protected=state["protected"],
                    findings=[item.model_dump() for item in state["findings"]],
                ),
            )
        except Halt:
            return {"stop": True, "attempts": attempts}
        candidate = revision.artifact
        if (
            not candidate.strip()
            or any(candidate.strip() == item.strip() for item in state["seen"])
            or any(text not in candidate for text in state["protected"])
        ):
            execution.warnings.append("Rejected repeated output or loss of protected content.")
            return {"stop": True, "attempts": attempts}
        return {"candidate": candidate, "seen": [*state["seen"], candidate], "attempts": attempts}

    async def arun(
        self,
        *,
        artifact: str,
        criteria: Sequence[str],
        revise: bool = True,
        protected: Sequence[str] = (),
    ) -> ReviewResult:
        validate_rubric(artifact, criteria)
        if any(not part or part not in artifact for part in protected):
            raise ValueError("Every protected substring must be present in the original artifact")
        execution = Execution(self.config.limits)
        state = await self._graph.ainvoke(
            ReviewState(
                candidate=artifact,
                original=artifact,
                criteria=list(criteria),
                protected=list(protected),
                revise=revise,
                attempts=0,
                seen=[artifact],
            ),
            config=graph_config(),
            context=execution,
        )
        checked = state.get("checked", False)
        findings = state.get("findings", [])
        satisfactory = checked and (
            not revise or not any(f.severity == "blocking" for f in findings)
        )
        return ReviewResult(
            **execution.fields("completed" if satisfactory else "partial"),
            original_artifact=artifact,
            revised_artifact=state["best"],
            findings=findings,
            evaluated=checked,
            revisions_attempted=state["attempts"],
        )

    def run(
        self,
        *,
        artifact: str,
        criteria: Sequence[str],
        revise: bool = True,
        protected: Sequence[str] = (),
    ) -> ReviewResult:
        return run_sync(
            lambda: self.arun(
                artifact=artifact, criteria=criteria, revise=revise, protected=protected
            )
        )
