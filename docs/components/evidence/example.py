"""Keep the supported rehearsal date and withhold the unsupported launch date."""

from . import attach


def reply():
    return {
        "answer": "The rehearsal is Monday. The launch is Tuesday.",
        "sources": [{"id": "notice", "text": "The rehearsal is Monday."}],
    }


def demo_model(request):
    assert request.stage == "evidence.verify"
    return {
        "verdicts": [
            {
                "claim_id": "C1",
                "verdict": "supported",
                "reason": "The notice gives the rehearsal date.",
                "evidence": [{"source_id": "notice", "quote": "The rehearsal is Monday."}],
            },
            {
                "claim_id": "C2",
                "verdict": "unsupported",
                "reason": "The notice gives no launch date.",
                "evidence": [],
            },
        ]
    }


if __name__ == "__main__":
    checked_reply = attach(reply, model=demo_model)
    print(checked_reply()["answer"])
