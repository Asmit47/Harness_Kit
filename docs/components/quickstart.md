# Five-minute component quickstart

Try Action Confirmation with a simulated ₹1,499 refund. The original agent says the payment completed. The destination still shows it as pending, so the attached component corrects the reply before the customer sees it.

## Run the example

Use Python 3.11 or newer. Put the Action Confirmation ZIP in a new directory and run these commands from that directory. Substitute the version shown in your ZIP filename. From a checkout, run `python tools/export_components.py --component action_confirmation` to build the ZIP in `dist`.

```sh
python -m zipfile -e action_confirmation-0.2.1.zip .
python -m venv .venv
.venv/bin/python -m pip install -r action_confirmation/requirements.txt
.venv/bin/python -m action_confirmation.example
```

On Windows, use `./.venv/Scripts/python.exe` in the last two commands. Installing Pydantic requires access to a package index or a local wheel cache. The example needs no model key or payment credentials.

```text
Original reply
Your ₹1,499 refund was completed.

Checked reply
The action is pending.
Refund writes in the checked run = 1
```

## Add it to an existing agent

Copy `action_confirmation/` next to your Python application and install its `requirements.txt`. Wrap the function that prepares the final reply. Your existing tool still submits the action. The component reads its status using the lookup you supply.

```python
from action_confirmation import attach

reply = attach(reply, lookup=read_destination)
```

The host supplies the original receipt and intended effect in an `actions` field. The lookup reads the destination record for that operation and returns the observed effect, caller scope, status and observation time. If you already have the trusted observation, put it alongside the receipt and intent. See the action guide and the included `example.py` for the record format. [Action Confirmation guide](action/COMPONENT.md)

If your agent uses different field names, configure them explicitly.

```python
reply = attach(reply, lookup=read_destination, answer="final_answer", actions="refund_record")
```

In LangGraph, wrap the answer node before compiling a graph that saves chat history. Expose the checked result after the node finishes and show a progress indicator while it runs. Use the same checked message for the visible reply, saved history and next turn.

```python
graph.add_node("reply", attach(reply, lookup=read_destination))
```

Use checked state updates to render the reply. Keep provider token streams and raw draft fields out of the interface. Put the write and its receipt in a separate checkpointed step before the reply node, and use the destination's operation ID to make any write retries safe. On a new turn, supply the action records for that turn.

## Choose the next component

| Need | Example command from the folder above the package | Guide |
|---|---|---|
| Check facts against sources | `python -m evidence_checker.example` | [Evidence Checker](evidence/COMPONENT.md) |
| Verify an action outcome | `python -m action_confirmation.example` | [Action Confirmation](action/COMPONENT.md) |
| Return fields backed by source text | `python -m extract_and_check.example` | [Extract-and-Check](extract_and_check/COMPONENT.md) |
| Enforce response criteria | `python -m rubric_checker.example` | [Rubric Checker](rubric/COMPONENT.md) |

Each ZIP includes its own guide, requirements and example. Place additional component folders alongside the first one. You can attach them together through `attach_checks`. [Composition example](../../README.md#portable-components)

## Update or remove a component

To update, stop the host and move the old folder out of its import path. Extract or copy in the new folder under the same name, install its requirements and rerun the example and your integration tests. Check the version with `python -c "import action_confirmation; print(action_confirmation.__version__)"`. Keep the old folder available if you need to restore it.

To remove a component, remove its import and attachment. If other checks are composed with it, keep those configured. Update any graph routes and downstream code that depend on its result fields, then remove the folder. Run one representative case to check the new behavior.
