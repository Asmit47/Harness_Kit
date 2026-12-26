# Extract-and-Check

Copy the `extract_and_check` folder into a Python 3.11+ project with Pydantic 2.12 or newer in the 2.x series. Supply decoded document text, a Pydantic schema and a structured model callable. An existing LangChain chat model also works with the host’s provider dependencies.

## Try it

From the folder that contains `extract_and_check`, install the listed dependency and run the example. Its model reads a simulated receipt.

```sh
python -m pip install -r extract_and_check/requirements.txt
python -m extract_and_check.example
```

```text
{'amount': 1499}
```

The attached checker replaces a draft amount of 1599 with the amount supported by the receipt.

## Connect to your agent

- Map custom fields with `document="receipt_text", result="checked_fields"`. The wrapped function or LangGraph node returns a dictionary. Its output receives only schema-validated values backed by checked spans.
- Read the result field before constructing an answer, storing extracted data or preparing an action. In LangGraph, declare the result field in the host’s state schema. A field with no adequate evidence is absent. An empty result cannot authorize a downstream action.
- Use `extract_and_check` or `aextract_and_check` for spans, conflicts, invalid fields and coverage. A validated schema can include defaults, so use the attached field or `partial_data` with evidence when a value must come from the document.
- Use `extract_check(...)` with `attach_checks` to compose checks. Extraction updates the structured field. Evidence or action checks handle free-text claims in the same reply.

## Update or remove

The archive filename and `extract_and_check.__version__` show the version. To update, move the current folder out of the project and copy in the replacement under the same package name. Install its listed requirements, then rerun the example and your integration tests.

To remove the component, remove its import and attachment, then delete the folder. Update any consumers of its output before removing it.
