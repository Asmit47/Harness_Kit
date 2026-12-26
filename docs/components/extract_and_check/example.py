"""Replace a draft amount with the value supported by the receipt."""

from pydantic import BaseModel

from . import attach


class Receipt(BaseModel):
    amount: int


def read_receipt():
    return {"document": "Refund amount: ₹1499.", "extracted": {"amount": 1599}}


def demo_model(request):
    if request.stage == "extraction.extract":
        return {"fields": [{"field": "amount", "value": 1499, "quote": "Refund amount: ₹1499."}]}
    assert request.stage == "extraction.verify"
    return {"decisions": [{"index": 0, "verdict": "supported", "reason": "Exact receipt amount."}]}


if __name__ == "__main__":
    checked_receipt = attach(read_receipt, model=demo_model, schema=Receipt)
    print(checked_receipt()["extracted"])
