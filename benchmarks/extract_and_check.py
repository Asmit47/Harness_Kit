"""Compare one structured call, Extraction and extract-and-check offline."""

import argparse
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

from pydantic import BaseModel

from harness_kit import ExtractionConfig, ExtractionHarness, Limits
from harness_kit.components import aextract_and_check
from harness_kit.extraction import Candidates
from harness_kit.runtime import Execution, as_model, run_sync


class Invoice(BaseModel):
    amount: int


TEXT = "Amount: 42"
FIELD = {"field": "amount", "value": 42, "quote": TEXT, "offset": 0}
FIXTURES = {
    "supported": (TEXT, [FIELD], 42),
    "wrong_value": (TEXT, [{**FIELD, "value": 99}], 42),
    "wrong_field": ("Subtotal: 42", [{**FIELD, "quote": "Subtotal: 42"}], None),
    "bad_offset": ("Invoice. " + TEXT, [FIELD], 42),
    "conflict": (
        TEXT + ". Amount: 12",
        [FIELD, {**FIELD, "value": 12, "quote": "Amount: 12", "offset": 12}],
        None,
    ),
    "missing": ("Invoice 27", [], None),
}
SCRIPT_VERDICTS = {
    "supported": "supported",
    "wrong_value": "unsupported",
    "wrong_field": "unsupported",
    "bad_offset": "supported",
}
CONFIG = ExtractionConfig(repair=False, limits=Limits(model_calls=4, tool_calls=0, seconds=30))


async def run_case(case, variant, repeat):
    text, candidates, expected = FIXTURES[case]

    def model(req):
        if req.stage == "extraction.verify":
            return {
                "decisions": [
                    {
                        "index": check["index"],
                        "verdict": SCRIPT_VERDICTS[case],
                        "reason": "Scripted verdict for the field and its quoted span.",
                    }
                    for check in req.data["checks"]
                ]
            }
        return {"fields": candidates}

    started = perf_counter()
    if variant == "structured_call":
        execution = Execution(CONFIG.limits)
        raw = await execution.ask(
            as_model(model),
            "baseline.extract",
            Candidates,
            "Extract the fields and evidence.",
            {"text": text, "schema": Invoice.model_json_schema()},
        )
        first = next((item for item in raw.fields if item.field == "amount"), None)
        value = first.value if first else None
        spans = [(first.offset, first.quote)] if first else []
        metrics = execution.metrics
        status = "completed"
    else:
        if variant == "extraction":
            result = await ExtractionHarness(model, CONFIG).arun(text=text, schema=Invoice)
        else:
            result = await aextract_and_check(text=text, schema=Invoice, model=model, config=CONFIG)
        value = result.partial_data.get("amount")
        spans = [(span.start, span.quote) for span in result.evidence.get("amount", [])]
        metrics = result.metrics
        status = result.status
    elapsed = (perf_counter() - started) * 1000
    correct = value is not None and value == expected
    return {
        "case": case,
        "repeat": repeat,
        "variant": variant,
        "value": value,
        "expected": expected,
        "correct_value": correct,
        "exact_span_with_correct_value": correct and (text.find(TEXT), TEXT) in spans,
        "false_acceptance": value is not None and not correct,
        "model_calls": metrics.model_calls,
        "tool_calls": metrics.tool_calls,
        "status": status,
        "elapsed_ms": elapsed,
    }


async def report(repetitions):
    variants = ("structured_call", "extraction", "extract_and_check")
    rows = [
        await run_case(case, variant, repeat)
        for repeat in range(repetitions)
        for case in FIXTURES
        for variant in variants
    ]
    quality, performance = {}, {}
    for variant in variants:
        group = [row for row in rows if row["variant"] == variant]
        true_positives = sum(row["correct_value"] for row in group)
        predicted = sum(row["value"] is not None for row in group)
        expected = sum(row["expected"] is not None for row in group)
        elapsed = sorted(row["elapsed_ms"] for row in group)
        quality[variant] = {
            "correct_values": true_positives,
            "precision": true_positives / predicted if predicted else None,
            "recall": true_positives / expected,
            "correct_values_with_exact_spans": sum(
                row["exact_span_with_correct_value"] for row in group
            ),
            "false_acceptances": sum(row["false_acceptance"] for row in group),
        }
        performance[variant] = {
            "median_ms": median(elapsed),
            "p95_ms": elapsed[math.ceil(len(elapsed) * 0.95) - 1],
            "model_calls": sum(row["model_calls"] for row in group),
            "tool_calls": sum(row["tool_calls"] for row in group),
        }
    return {
        "dataset": "extract-and-check-offline-v1",
        "model": "scripted",
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("harness-kit", "pydantic", "langgraph")},
        "config": CONFIG.model_dump(),
        "repetitions": repetitions,
        "quality": quality,
        "performance": performance,
        "runs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--repetitions", type=int, default=1)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    data = run_sync(lambda: report(args.repetitions))
    if args.out:
        args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in data.items() if key != "runs"}, indent=2))


if __name__ == "__main__":
    main()
