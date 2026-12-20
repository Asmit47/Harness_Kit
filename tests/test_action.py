import asyncio
from time import time

import pytest

from harness_kit.components import ActionIntent, ActionObservation, aconfirm_action, confirm_action
from harness_kit.personal import ActionReceipt


@pytest.fixture
def receipt():
    return ActionReceipt(action_id="local-123", tool="invite", status="unknown")


@pytest.fixture
def intent():
    return ActionIntent(
        user_id="u1",
        session_id="s1",
        operation_id="destination-456",
        effect={"kind": "invite", "recipient": "Alex", "seats": 1},
    )


def observation(intent, status="completed", *, age=0):
    return {
        "intent": intent,
        "status": status,
        "observed_at": time() - age,
        "evidence_ref": "invitation/456",
    }


@pytest.mark.parametrize(
    "destination, outcome, reason",
    [
        ("completed", "confirmed", "destination_confirmed"),
        ("not_completed", "not_completed", "destination_terminal_failure"),
        ("pending", "unknown", "operation_pending"),
    ],
)
def test_check_supplied_observation_without_read(receipt, intent, destination, outcome, reason):
    orig = receipt.model_dump()
    report = confirm_action(receipt, intent=intent, observation=observation(intent, destination))
    assert report.status == outcome and report.reason == reason
    assert report.action_id == receipt.action_id
    assert report.evidence_ref == "invitation/456"
    assert report.read_count == 0 and receipt.model_dump() == orig


@pytest.mark.parametrize("status", ["rejected", "skipped"])
def test_never_queries_for_non_dispatch(receipt, intent, status):
    receipt.status = status
    report = confirm_action(
        receipt, intent=intent, lookup=lambda _: pytest.fail("Action was never dispatched")
    )
    assert report.status == "not_completed" and report.reason == f"receipt_{status}"
    assert report.read_count == 0


def test_callback_success_without_destination_evidence_is_unknown(receipt, intent):
    receipt.status = "succeeded"
    report = confirm_action(receipt, intent=intent)
    assert report.status == "unknown" and report.reason == "missing_observation"
    report = confirm_action(receipt, lookup=lambda _: pytest.fail("No operation correlation"))
    assert report.status == "unknown" and report.reason == "missing_correlation"
    assert report.read_count == 0


@pytest.mark.parametrize(
    "change",
    [
        {"user_id": "other"},
        {"session_id": "other"},
        {"operation_id": "other"},
        {"effect": {"kind": "invite", "recipient": "Chris", "seats": 1}},
        {"effect": {"kind": "invite", "recipient": "Alex", "seats": True}},
    ],
)
def test_mismatched_scope_operation_and_effect_stay_unknown(receipt, intent, change):
    other = intent.model_copy(update=change)
    report = confirm_action(receipt, intent=intent, observation=observation(other))
    assert report.status == "unknown" and report.reason == "mismatched_intent"
    assert report.evidence_ref is None


@pytest.mark.parametrize("age", [61, -1])
def test_stale_or_future_observation_stays_unknown(receipt, intent, age):
    report = confirm_action(receipt, intent=intent, observation=observation(intent, age=age))
    assert report.status == "unknown" and report.reason == "stale_observation"
    assert report.evidence_ref is None


def test_bad_observations_and_missing_destination_record(receipt, intent):
    malformed_model = ActionObservation.model_validate(observation(intent))
    malformed_model.status = "made_up"
    for bad in ({}, {**observation(intent), "status": "error"}, malformed_model):
        report = confirm_action(receipt, intent=intent, observation=bad)
        assert report.status == "unknown" and report.reason == "invalid_observation"
    report = confirm_action(receipt, intent=intent, lookup=lambda _: None)
    assert report.status == "unknown" and report.reason == "missing_observation"
    assert report.read_count == 1


def test_read_exactly_once_and_supply_copy_to_callback(receipt, intent):
    reads = []

    def lookup(query):
        reads.append(query)
        query.effect["recipient"] = "Chris"
        return observation(query)

    report = confirm_action(receipt, intent=intent, lookup=lookup)
    assert report.status == "unknown" and report.reason == "mismatched_intent"
    assert intent.effect["recipient"] == "Alex"
    assert report.read_count == len(reads) == 1


async def test_lookup_timeout_and_failure_are_sanitized_without_retry(receipt, intent):
    reads = []

    async def lookup(query):
        reads.append(query)
        await asyncio.sleep(2)

    report = await aconfirm_action(receipt, intent=intent, lookup=lookup, timeout_seconds=0.05)
    assert report.status == "unknown" and report.reason == "lookup_timeout"
    assert report.read_count == len(reads) == 1

    def failed(_):
        raise OSError("private provider details")

    report = await aconfirm_action(receipt, intent=intent, lookup=failed)
    assert report.status == "unknown" and report.reason == "lookup_callback_failed"
    assert "private" not in report.model_dump_json() and report.read_count == 1


def test_invalid_options_fail_before_lookup(receipt, intent):
    def lookup(_):
        pytest.fail("Invalid options must fail before a read")

    for options in (
        {"observation": observation(intent)},
        {"max_age_seconds": 0},
        {"timeout_seconds": 0},
        {"max_age_seconds": float("inf")},
    ):
        with pytest.raises(ValueError):
            confirm_action(receipt, intent=intent, lookup=lookup, **options)
