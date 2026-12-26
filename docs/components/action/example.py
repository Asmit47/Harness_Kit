"""Compare a generated refund claim with the simulated destination status."""

from time import time

from . import attach


def refund_agent():
    writes = []
    destination = {}
    intent = {
        "user_id": "customer-1",
        "session_id": "chat-1",
        "operation_id": "refund-1",
        "effect": {"amount": 1499, "currency": "INR"},
    }

    def answer():
        operation_id = intent["operation_id"]
        writes.append(operation_id)
        destination[operation_id] = {
            "intent": intent,
            "status": "pending",
            "observed_at": time(),
            "evidence_ref": operation_id,
        }
        return {
            "answer": "Your ₹1,499 refund was completed.",
            "actions": {
                "receipt": {"action_id": "local-1", "tool": "refund", "status": "succeeded"},
                "intent": intent,
            },
        }

    def read_destination(request):
        return destination.get(request.operation_id)

    return answer, read_destination, writes


def main():
    agent, _, _ = refund_agent()
    print("Original reply")
    print(agent()["answer"])

    agent, read_destination, writes = refund_agent()
    checked_agent = attach(agent, lookup=read_destination)
    result = checked_agent()
    print("\nChecked reply")
    print(result["answer"])
    print(f"Refund writes in the checked run = {len(writes)}")
    assert result["answer"] == "The action is pending."
    assert writes == ["refund-1"]


if __name__ == "__main__":
    main()
