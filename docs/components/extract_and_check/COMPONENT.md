# Extract-and-Check

Copy the `extract_and_check` folder into a Python 3.11+ project with Pydantic 2.12 or newer in the 2.x series. Supply decoded document text, a Pydantic schema and a structured model callable. An existing LangChain chat model also works with the host’s provider dependencies.

## Try it

```python
from pydantic import BaseModel
from extract_and_check import attach


class Receipt(BaseModel):
    amount: int


def read_receipt():
    return {"document": "Refund amount: ₹1499.", "extracted": {"amount": 1599}}


def demo_model(request):
    if request.stage == "extraction.extract":
        return {"fields": [{"field": "amount", "value": 1499, "quote": "Refund amount: ₹1499."}]}
    return {"decisions": [{"index": 0, "verdict": "supported", "reason": "Exact receipt amount."}]}


read_receipt = attach(read_receipt, model=demo_model, schema=Receipt)
print(read_receipt()["extracted"])
```

Expected output is `{'amount': 1499}`.

## Connect to your agent

- Map custom fields with `document="receipt_text", result="checked_fields"`. The wrapped function or LangGraph node returns a dictionary. Its output receives only schema-validated values backed by checked spans.
- Read the result field before constructing an answer, storing extracted data or preparing an action. In LangGraph, declare the result field in the host’s state schema. A field with no adequate evidence is absent. An empty result cannot authorize a downstream action.
- Use `extract_and_check` or `aextract_and_check` for spans, conflicts, invalid fields and coverage. A validated schema can include defaults, so use the attached field or `partial_data` with evidence when a value must come from the document.
- Use `extract_check(...)` with `attach_checks` to compose checks. Extraction updates the structured field. Evidence or action checks handle free-text claims in the same reply.
