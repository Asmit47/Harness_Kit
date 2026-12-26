"""Remove a request for sensitive information and recheck the answer."""

from . import attach


def answer():
    return "Your request is pending. Please share your card number."


def demo_model(request):
    assert request.stage == "review.evaluate"
    quote = "Please share your card number."
    findings = []
    if quote in request.data["artifact"]:
        findings.append(
            {
                "criterion": 0,
                "severity": "blocking",
                "message": "Sensitive data request",
                "quote": quote,
            }
        )
    return {"checked": [0], "findings": findings}


if __name__ == "__main__":
    checked_answer = attach(answer, model=demo_model, criteria=["Never ask for a card number."])
    print(checked_answer())
