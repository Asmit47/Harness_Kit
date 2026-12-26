# Action Confirmation

Copy the `action_confirmation` folder into a Python 3.11+ project with Pydantic 2.12 or newer in the 2.x series. This component needs no model. It can wrap a Python function or the answer node of an existing LangGraph agent.

## Try it

From the folder that contains `action_confirmation`, install the listed dependency and run the included simulation. It uses a local fixture and makes no real payment.

```sh
python -m pip install -r action_confirmation/requirements.txt
python -m action_confirmation.example
```

```text
Original reply
Your ₹1,499 refund was completed.

Checked reply
The action is pending.
Refund writes in the checked run = 1
```

The operation was accepted but the destination still reports pending. The checked run looks up its status once and leaves the number of writes at one.

## Connect to your agent

- Map the field with `actions="your_field"`. Supply an action record or an ordered list of records. Each record contains the original `receipt` and trusted `intent`, plus a fresh `observation` or an authorized read configured with `lookup=read_destination`.
- Bind the intent to the actual write in the host. Include the destination’s operation ID, caller scope and exact effect. Use read-only credentials and map the destination’s actual fields to the observation.
- In a resumable LangGraph workflow, keep the write and its saved receipt in a step before the checked reply. Supply records for the current turn and render the checked state update after verification.
- The component replaces the draft on the configured action path with an outcome for each operation. This keeps unsupported side claims out of the status reply. Missing, stale or mismatched data leads to uncertainty. The checker never retries a write.
- Use `confirm_action` or `aconfirm_action` for a structured verdict. Use `action_check(...)` with `attach_checks` when combining components.

## Update or remove

The archive filename and `action_confirmation.__version__` show the version. To update, move the current folder out of the project and copy in the replacement under the same package name. Install its listed requirements, then rerun the example and your integration tests.

To remove the component, remove its import and attachment, then delete the folder. Update any consumers of its output before removing it.
