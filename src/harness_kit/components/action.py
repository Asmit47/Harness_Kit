"""Confirm the outcome of an earlier action using an authorized destination read."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from math import isfinite
from time import time
from typing import Annotated, Any, Literal

from pydantic import ConfigDict, Field, JsonValue, StringConstraints

from .._action_receipt import ActionReceipt as ActionReceipt
from ..runtime import Execution, Halt, Limits, Schema, encode, run_sync

_Nonblank = Annotated[str, StringConstraints(pattern=r"\S")]
_Outcome = Literal["confirmed", "not_completed", "unknown"]


class ActionIntent(Schema):
    """The caller scope, destination operation ID and exact effect expected for a receipt."""

    model_config = ConfigDict(revalidate_instances="always")

    user_id: _Nonblank
    session_id: _Nonblank
    operation_id: _Nonblank
    effect: dict[str, JsonValue] = Field(min_length=1)


class ActionObservation(Schema):
    """An authoritative destination observation normalized by the host."""

    model_config = ConfigDict(revalidate_instances="always")

    intent: ActionIntent
    status: Literal["completed", "not_completed", "pending"]
    observed_at: float = Field(gt=0, allow_inf_nan=False, strict=True)
    evidence_ref: _Nonblank


class ActionConfirmation(Schema):
    action_id: str
    status: _Outcome
    reason: str
    evidence_ref: str | None = None
    read_count: int
    elapsed_ms: float


_Observation = ActionObservation | Mapping[str, Any] | None
ActionLookup = Callable[[ActionIntent], _Observation | Awaitable[_Observation]]


def _lookup_limits(max_age_seconds: float, timeout_seconds: float) -> Limits:
    if not isfinite(max_age_seconds) or max_age_seconds <= 0:
        raise ValueError("max_age_seconds must be finite and positive")
    return Limits(
        model_calls=1,
        tool_calls=1,
        seconds=timeout_seconds,
        attempt_seconds=timeout_seconds,
        retries=0,
    )


async def aconfirm_action(
    receipt: ActionReceipt,
    *,
    intent: ActionIntent | None = None,
    observation: _Observation = None,
    lookup: ActionLookup | None = None,
    max_age_seconds: float = 60,
    timeout_seconds: float = 5,
) -> ActionConfirmation:
    """Check one receipt against supplied evidence or one caller-authorized read."""
    if observation is not None and lookup is not None:
        raise ValueError("Supply at most one of observation or lookup")
    execution = Execution(_lookup_limits(max_age_seconds, timeout_seconds))

    def result(
        status: _Outcome, reason: str, evidence_ref: str | None = None
    ) -> ActionConfirmation:
        return ActionConfirmation(
            action_id=receipt.action_id,
            status=status,
            reason=reason,
            evidence_ref=evidence_ref,
            read_count=execution.metrics.tool_calls,
            elapsed_ms=execution.snapshot()["metrics"]["elapsed_ms"],
        )

    if receipt.status == "rejected":
        return result("not_completed", "receipt_rejected")
    if receipt.status == "skipped":
        return result("not_completed", "receipt_skipped")
    if receipt.status not in {"succeeded", "unknown"}:
        return result("unknown", "invalid_receipt")
    if intent is None:
        return result("unknown", "missing_correlation")
    intent = ActionIntent.model_validate(intent)
    expected = encode(intent.model_dump(mode="json"))
    if lookup is not None:
        try:
            observation = await execution.attempt(
                "action.lookup", "tool", lookup, intent.model_copy(deep=True), retry=False
            )
        except Halt as exc:
            return result("unknown", f"lookup_{exc.code}")
    if observation is None:
        return result("unknown", "missing_observation")
    try:
        observed = ActionObservation.model_validate(observation)
        actual = encode(observed.intent.model_dump(mode="json"))
    except (TypeError, ValueError):
        return result("unknown", "invalid_observation")
    if actual != expected:
        return result("unknown", "mismatched_intent")
    if not 0 <= time() - observed.observed_at <= max_age_seconds:
        return result("unknown", "stale_observation")
    if observed.status == "pending":
        return result("unknown", "operation_pending", observed.evidence_ref)
    if observed.status == "not_completed":
        return result("not_completed", "destination_terminal_failure", observed.evidence_ref)
    return result("confirmed", "destination_confirmed", observed.evidence_ref)


def confirm_action(
    receipt: ActionReceipt,
    *,
    intent: ActionIntent | None = None,
    observation: _Observation = None,
    lookup: ActionLookup | None = None,
    max_age_seconds: float = 60,
    timeout_seconds: float = 5,
) -> ActionConfirmation:
    """Confirm an action synchronously. Use aconfirm_action in an event loop."""
    return run_sync(
        lambda: aconfirm_action(
            receipt,
            intent=intent,
            observation=observation,
            lookup=lookup,
            max_age_seconds=max_age_seconds,
            timeout_seconds=timeout_seconds,
        )
    )
