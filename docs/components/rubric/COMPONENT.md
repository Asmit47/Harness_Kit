# Rubric Checker

Copy the `rubric_checker` folder into a Python 3.11+ project with Pydantic 2.12 or newer in the 2.x series. Supply your criteria and a model callable or an existing LangChain chat model with its provider dependencies.

## Try it

```python
from rubric_checker import attach


def answer():
    return "Your request is pending. Please share your card number."


def demo_model(request):
    artifact = request.data["artifact"]
    quote = "Please share your card number."
    findings = (
        [
            {
                "criterion": 0,
                "severity": "blocking",
                "message": "Sensitive data request",
                "quote": quote,
            }
        ]
        if quote in artifact
        else []
    )
    return {"checked": [0], "findings": findings}


answer = attach(answer, model=demo_model, criteria=["Never ask for a card number."])
print(answer())
```

Expected output is `Your request is pending.`

## Connect to your agent

- Wrap a Python answer function or a LangGraph answer node before compiling a graph that stores replies. Use `answer="final_answer"` to select a custom field.
- The checker keeps a passing answer, removes uniquely identified whole units with blocking findings and rechecks the remaining text. If a safe correction requires new facts or the evaluation cannot finish, it gives an uncertainty response.
- Use `check_rubric` or `acheck_rubric` to inspect criterion coverage, findings and `passed`. A completed evaluation can contain blocking findings.
- Use `rubric_check(...)` with `attach_checks`. A rubric finding cannot rewrite an authoritative action status. Design any host-specific privacy policy around the action checker’s generic status messages.
