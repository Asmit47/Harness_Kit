"""Check an answer against configured criteria and enforce blocking findings."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import Field

from .._rubric import Finding, Validator, evaluate_rubric, validate_rubric
from ..runtime import Execution, Limits, Result, as_model, run_sync
from ._attachment import Check, Reply, attach_checks, reply_units

_LIMITS = Limits(model_calls=2, tool_calls=4, seconds=30, retries=0)
_FALLBACK = "I couldn’t verify that the answer meets the required criteria."


class RubricResult(Result):
    checked_criteria: list[int] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    passed: bool = False


async def acheck_rubric(
    *,
    artifact: str,
    criteria: Sequence[str],
    model: Any,
    validators: Sequence[Validator] = (),
    limits: Limits | None = None,
) -> RubricResult:
    """Check each criterion and report coverage separately from the verdict."""
    validate_rubric(artifact, criteria)
    execution = Execution(limits or _LIMITS)
    findings, covered, complete = await evaluate_rubric(
        artifact, criteria, as_model(model), validators, execution
    )
    return RubricResult(
        **execution.fields("completed" if complete else "partial"),
        checked_criteria=covered,
        findings=findings,
        passed=complete and not any(item.severity == "blocking" for item in findings),
    )


def check_rubric(
    *,
    artifact: str,
    criteria: Sequence[str],
    model: Any,
    validators: Sequence[Validator] = (),
    limits: Limits | None = None,
) -> RubricResult:
    return run_sync(
        lambda: acheck_rubric(
            artifact=artifact, criteria=criteria, model=model, validators=validators, limits=limits
        )
    )


def rubric_check(
    *,
    model: Any,
    criteria: Sequence[str],
    validators: Sequence[Validator] = (),
    limits: Limits | None = None,
) -> Check:
    """Configure a rubric check for an agent's final answer."""
    validate_rubric("answer", criteria)
    rules = tuple(criteria)
    validators = tuple(validators)
    evaluator = as_model(model)

    async def apply(reply: Reply) -> None:
        draft = reply.final_text
        execution = Execution(limits or _LIMITS)
        findings, _, complete = await evaluate_rubric(
            draft, rules, evaluator, validators, execution
        )
        blockers = [item for item in findings if item.severity == "blocking"]
        if complete and not blockers:
            return

        # A rubric can remove draft prose. It cannot change a verified action outcome.
        reply.text = _FALLBACK
        if reply.action_text is not None or not complete:
            return
        units = reply_units(draft)
        remove = set()
        for item in blockers:
            if item.quote is None or units.count(item.quote) != 1:
                return
            remove.add(item.quote)
        revised = " ".join(unit for unit in units if unit not in remove)
        if not revised:
            return
        remaining, _, checked = await evaluate_rubric(
            revised, rules, evaluator, validators, execution
        )
        if checked and not any(item.severity == "blocking" for item in remaining):
            reply.text = revised

    return Check("rubric", apply)


def attach_rubric(
    target: Any,
    *,
    model: Any,
    criteria: Sequence[str],
    validators: Sequence[Validator] = (),
    limits: Limits | None = None,
    answer: str | None = None,
) -> Any:
    """Attach a rubric without regenerating or adding facts to the reply."""
    check = rubric_check(model=model, criteria=criteria, validators=validators, limits=limits)
    return attach_checks(target, check, answer=answer)
