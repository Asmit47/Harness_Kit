"""Run with python -m examples.extract_and_check. Model responses are scripted."""

import asyncio
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from harness_kit import ExtractionHarness, ExtractionResult, ModelRequest
from harness_kit.components import aextract_and_check


class Invoice(BaseModel):
    amount: int


class State(TypedDict, total=False):
    invoice_text: str
    parsed: ExtractionResult[Invoice]


def scripted_model(request: ModelRequest) -> dict:
    if request.stage in {"extraction.extract", "extraction.repair"}:
        value = 99 if request.stage == "extraction.extract" else 42
        return {"fields": [{"field": "amount", "value": value, "quote": "Amount: 42"}]}
    if request.stage == "extraction.verify":
        return {
            "decisions": [
                {
                    "index": item["index"],
                    "verdict": "supported" if item["value"] == 42 else "unsupported",
                    "reason": "The quoted amount is 42.",
                }
                for item in request.data["checks"]
            ]
        }
    raise ValueError(request.stage)


def host_graph(*, with_check: bool):
    async def parse(state: State) -> State:
        if with_check:
            result = await aextract_and_check(
                text=state["invoice_text"], schema=Invoice, model=scripted_model
            )
        else:
            result = await ExtractionHarness(scripted_model).arun(
                text=state["invoice_text"], schema=Invoice
            )
        return {"parsed": result}

    graph = StateGraph(State)
    graph.add_node("parse", parse)
    graph.add_edge(START, "parse")
    graph.add_edge("parse", END)
    return graph.compile()


async def main() -> None:
    inputs = {"invoice_text": "Invoice 27. Amount: 42."}
    before = (await host_graph(with_check=False).ainvoke(inputs))["parsed"]
    after = (await host_graph(with_check=True).ainvoke(inputs))["parsed"]
    assert before.data == Invoice(amount=99)
    assert after.data == Invoice(amount=42)
    assert before.metrics.model_calls == 1 and after.metrics.model_calls == 4
    print("Offline example with scripted responses.")
    print(
        f"Extraction: amount {before.data.amount}, using quote {before.evidence['amount'][0].quote!r}"
    )
    print(f"Extract and check: amount {after.data.amount}, after one targeted repair")
    print(f"Model calls: {before.metrics.model_calls} before, {after.metrics.model_calls} after")


if __name__ == "__main__":
    asyncio.run(main())
