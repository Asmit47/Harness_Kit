# Action Confirmation

Copy the `action_confirmation` folder into a Python 3.11+ project with Pydantic 2.12 or newer in the 2.x series. This component needs no model. It can wrap a Python function or the answer node of an existing LangGraph agent.

## Try it

```python
from time import time
from action_confirmation import attach

intent = {
    "user_id": "customer-1",
    "session_id": "chat-1",
    "operation_id": "refund-1",
    "effect": {"amount": 1499, "currency": "INR"},
}


def answer():
    return {
        "answer": "Your refund was completed.",
        "actions": {
            "receipt": {"action_id": "local-1", "tool": "refund", "status": "succeeded"},
            "intent": intent,
            "observation": {
                "intent": intent,
                "status": "pending",
                "observed_at": time(),
                "evidence_ref": "refund-1",
            },
        },
    }


answer = attach(answer)
print(answer()["answer"])
```

Expected output is `The action is pending.`

## Connect to your agent

- Map the field with `actions="your_field"`. Supply an action record or an ordered list of records. Each record contains the original `receipt` and trusted `intent`, plus a fresh `observation` or an authorized read configured with `lookup=read_destination`.
- Bind the intent to the actual write in the host. Include the destination’s operation ID, caller scope and exact effect. Use read-only credentials and map the destination’s actual fields to the observation.
- The component replaces the draft on the configured action path with an outcome for each operation. This keeps unsupported side claims out of the status reply. Missing, stale or mismatched data leads to uncertainty. The checker never retries a write.
- Use `confirm_action` or `aconfirm_action` for a structured verdict. Use `action_check(...)` with `attach_checks` when combining components.
