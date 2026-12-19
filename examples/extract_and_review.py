"""Run with python -m examples.extract_and_review."""

from pydantic import BaseModel

from harness_kit import ExtractionHarness, ReviewHarness


class Invoice(BaseModel):
    amount: int


def model(request):
    if request.stage == "extraction.extract":
        return {"fields": [{"field": "amount", "value": 42, "quote": "Amount: 42"}]}
    if request.stage == "review.evaluate":
        findings = (
            []
            if request.data["artifact"].endswith("42.")
            else [
                {"criterion": 0, "severity": "blocking", "message": "Include the invoice amount."}
            ]
        )
        return {"findings": findings, "checked": [0]}
    return {"artifact": "The invoice amount is 42."}


def main() -> None:
    extraction = ExtractionHarness(model).run(text="Amount: 42", schema=Invoice)
    assert extraction.data and extraction.data.amount == 42
    review = ReviewHarness(model).run(
        artifact="The invoice amount is missing.",
        criteria=[f"Include the amount {extraction.data.amount}"],
    )
    assert review.revised_artifact.endswith("42.")
    print(extraction.model_dump_json(indent=2))
    print(review.revised_artifact)


if __name__ == "__main__":
    main()
