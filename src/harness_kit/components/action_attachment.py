"""Publish action outcomes from an authorized destination observation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ._attachment import Check, Reply, attach_checks
from .action import (
    ActionConfirmation,
    ActionIntent,
    ActionLookup,
    ActionReceipt,
    _lookup_limits,
    aconfirm_action,
)


def action_check(
    *,
    actions: str = "actions",
    lookup: ActionLookup | None = None,
    max_age_seconds: float = 60,
    timeout_seconds: float = 5,
) -> Check:
    """Configure action confirmation for a host-owned action record or list."""
    if not actions.strip():
        raise ValueError("The actions field must be nonblank")
    _lookup_limits(max_age_seconds, timeout_seconds)

    async def apply(reply: Reply) -> None:
        records = reply.read(actions)
        if isinstance(records, Mapping):
            records = [records]
        elif not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            records = [None]
        if not records:
            records = [None]
        messages = []
        for i, record in enumerate(records, start=1):
            outcome = await confirm(record)
            label = "The action" if len(records) == 1 else f"Action {i}"
            if outcome is not None and outcome.status == "confirmed":
                messages.append(f"{label} completed.")
            elif outcome is not None and outcome.status == "not_completed":
                messages.append(f"{label} did not complete.")
            elif outcome is not None and outcome.reason == "operation_pending":
                messages.append(f"{label} is pending.")
            else:
                name = "the action" if len(records) == 1 else f"action {i}"
                messages.append(f"I couldn’t confirm whether {name} completed.")
        reply.action_text = "\n".join(messages)

    async def confirm(record: Any) -> ActionConfirmation | None:
        if not isinstance(record, Mapping):
            return None
        try:
            receipt = ActionReceipt.model_validate(record.get("receipt"), from_attributes=True)
            raw_intent = record.get("intent")
            intent = (
                ActionIntent.model_validate(raw_intent, from_attributes=True)
                if raw_intent is not None
                else None
            )
        except (TypeError, ValueError):
            return None
        observation = record.get("observation")
        return await aconfirm_action(
            receipt,
            intent=intent,
            observation=observation,
            lookup=lookup if observation is None else None,
            max_age_seconds=max_age_seconds,
            timeout_seconds=timeout_seconds,
        )

    return Check("action", apply, input_field=actions)


def attach_action(
    target: Any,
    *,
    actions: str = "actions",
    lookup: ActionLookup | None = None,
    answer: str | None = None,
    max_age_seconds: float = 60,
    timeout_seconds: float = 5,
) -> Any:
    """Attach action confirmation before an agent delivers its reply."""
    check = action_check(
        actions=actions,
        lookup=lookup,
        max_age_seconds=max_age_seconds,
        timeout_seconds=timeout_seconds,
    )
    if answer is not None and answer == actions:
        raise ValueError("Answer and action fields must be distinct")
    return attach_checks(target, check, answer=answer)
