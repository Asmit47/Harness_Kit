"""Run with python -m examples.confirm_action. The destination is in memory."""

from time import time

from pydantic import BaseModel

from harness_kit import Approval, ModelRequest, PersonalHarness, Tool
from harness_kit.components import ActionIntent, ActionObservation, confirm_action


class Invitation(BaseModel):
    recipient: str
    operation_id: str


def main() -> None:
    caller = {"user_id": "demo", "session_id": "studio"}
    operation_id = "demo-invitation-1"
    arguments = {"recipient": "Alex", "operation_id": operation_id}
    destination = {}
    writes = []
    intent = ActionIntent(
        **caller, operation_id=operation_id, effect={"kind": "invitation", "recipient": "Alex"}
    )

    def model(request: ModelRequest) -> dict:
        if request.stage == "personal.triage":
            return {"mode": "action", "tools": ["invite"]}
        if request.stage == "personal.next":
            return {"kind": "tool", "tool": "invite", "arguments": arguments}
        raise ValueError(request.stage)

    def send_invite(invitation: Invitation) -> None:
        writes.append(invitation.operation_id)
        key = (caller["user_id"], caller["session_id"], invitation.operation_id)
        destination[key] = {"kind": "invitation", "recipient": invitation.recipient}
        raise TimeoutError("Simulate a lost response after the destination saved the invitation")

    def authorized_lookup(query: ActionIntent) -> ActionObservation | None:
        if (query.user_id, query.session_id) != (caller["user_id"], caller["session_id"]):
            return None
        key = (query.user_id, query.session_id, query.operation_id)
        effect = destination.get(key)
        if effect is None:
            return None
        return ActionObservation(
            intent=ActionIntent(
                user_id=key[0], session_id=key[1], operation_id=key[2], effect=effect
            ),
            status="completed",
            observed_at=time(),
            evidence_ref=f"invitation/{key[2]}",
        )

    harness = PersonalHarness(
        model, write_tools=[Tool("invite", "Save an invitation.", Invitation, send_invite)]
    )
    pending = harness.run("Invite Alex.", **caller)
    proposal = pending.pending_actions[0]
    assert proposal.arguments == arguments and not writes
    # This approval simulates a click after the host displays the proposal.
    approval = Approval(action_id=proposal.id, digest=proposal.digest, decision="approve")
    result = harness.resume(pending.run_id, **caller, approval=approval)
    receipt = result.completed_actions[0]
    check = confirm_action(receipt, intent=intent, lookup=authorized_lookup)
    assert receipt.status == "unknown" and check.status == "confirmed"
    assert writes == [operation_id] and check.read_count == 1
    print(f"After timeout: {receipt.status}")
    print(f"After one destination read: {check.status} ({check.evidence_ref})")
    print(f"Total simulated writes: {len(writes)}")


if __name__ == "__main__":
    main()
