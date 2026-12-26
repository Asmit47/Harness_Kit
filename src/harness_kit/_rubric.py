"""Model and validator evaluation shared by standalone and graph review."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import Literal

from pydantic import Field

from .runtime import Execution, Halt, Model, Schema


class Finding(Schema):
    criterion: int = Field(ge=0)
    severity: Literal["blocking", "recommendation"]
    message: str = Field(min_length=1, max_length=1000)
    quote: str | None = Field(default=None, max_length=1000)


Validator = Callable[[str], Sequence[Finding] | Awaitable[Sequence[Finding]]]


class Evaluation(Schema):
    findings: list[Finding] = Field(max_length=24)
    checked: list[int] = Field(max_length=64)


def validate_rubric(artifact: str, criteria: Sequence[str]) -> None:
    if (
        not artifact.strip()
        or not criteria
        or len(criteria) > 64
        or any(not criterion.strip() for criterion in criteria)
    ):
        raise ValueError("A nonempty artifact and one to 64 nonempty criteria are required")


async def evaluate_rubric(
    candidate: str,
    criteria: Sequence[str],
    evaluator: Model,
    validators: Sequence[Validator],
    execution: Execution,
) -> tuple[list[Finding], list[int], bool]:
    findings: list[Finding] = []
    checked = True
    covered: list[int] = []
    for validator in validators:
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
            evaluator,
            "review.evaluate",
            Evaluation,
            "Check every criterion against the artifact. Return checked zero-based indices "
            "and findings. Report blockers for unmet requirements. Quote the artifact "
            "verbatim when localizing an issue. Use no quote for omissions.",
            {"criteria": criteria, "artifact": candidate},
        )
        covered = sorted({index for index in result.checked if 0 <= index < len(criteria)})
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
    return findings, covered, checked
