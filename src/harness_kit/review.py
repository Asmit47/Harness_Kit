"""Rubric-based review with bounded and rechecked revisions."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import Field

from .runtime import Execution, Halt, Limits, Result, Schema, as_model, graph_config, run_sync


class ReviewConfig(Schema):
    limits: Limits = Limits(model_calls=6, tool_calls=8, seconds=60)
    max_revisions: int = Field(default=2, ge=0, le=20)


class Finding(Schema):
    criterion: int = Field(ge=0)
    severity: Literal["blocking", "recommendation"]
    message: str = Field(min_length=1, max_length=1000)
    quote: str | None = Field(default=None, max_length=1000)


Validator = Callable[[str], Sequence[Finding] | Awaitable[Sequence[Finding]]]


class Evaluation(Schema):
    findings: list[Finding] = Field(max_length=24)
    checked: list[int] = Field(max_length=64)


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
        findings: list[Finding] = []
        checked = True
        for validator in self.validators:
            try:
                output = await execution.attempt(
                    "review.validator", "tool", validator, candidate, retry=False
                )
                findings.extend(Finding.model_validate(item) for item in output)
            except (Halt, TypeError, ValueError):
                execution.issue("review.validator", "validation_unavailable")
                checked = False
        try:
            result = await execution.ask(
                self.evaluator,
                "review.evaluate",
                Evaluation,
                "Check every criterion against the artifact. Return checked zero-based indices "
                "and findings. Report blockers for unmet requirements. Quote the artifact "
                "verbatim when localizing an issue. Use no quote for omissions.",
                {"criteria": criteria, "artifact": candidate},
            )
            checked = checked and set(result.checked) == set(range(len(criteria)))
            findings.extend(result.findings)
        except Halt:
            checked = False
        valid = [
            item
            for item in findings
            if item.criterion < len(criteria)
            and (item.quote is None or (item.quote.strip() and item.quote in candidate))
        ]
        if len(valid) != len(findings):
            execution.issue("review.evaluate", "invalid_finding")
            checked = False
        unique = {item.model_dump_json(): item for item in valid}
        findings = list(unique.values())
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
        if (
            not artifact.strip()
            or not criteria
            or len(criteria) > 64
            or any(not criterion.strip() for criterion in criteria)
        ):
            raise ValueError("A nonempty artifact and one to 64 nonempty criteria are required")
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
