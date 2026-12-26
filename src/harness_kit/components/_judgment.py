"""Shared prompt contract for checking whether sources entail a claim."""

from typing import Any

from ..runtime import Execution, Model, Output


async def _judge_evidence(
    execution: Execution,
    model: Model,
    stage: str,
    schema: type[Output],
    *,
    focus: str,
    directions: str,
    data: dict[str, Any],
) -> Output:
    return await execution.ask(
        model,
        stage,
        schema,
        focus + "fully entailed by its quoted evidence. " + directions,
        data,
    )
