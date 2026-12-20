"""Compare action confirmation with leaving every simulated timeout unknown."""

import argparse
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter, time

from harness_kit.components import ActionIntent, confirm_action
from harness_kit.personal import ActionReceipt

EXPECTED = {
    "lost_response": "confirmed",
    "terminal_failure": "not_completed",
    "delayed_visibility": "unknown",
    "wrong_caller": "unknown",
    "wrong_effect": "unknown",
    "malformed_observation": "unknown",
    "lookup_timeout": "unknown",
    "stale_observation": "unknown",
}


def run_case(case, variant, repeat):
    intent = ActionIntent(
        user_id="u1",
        session_id="s1",
        operation_id="destination-1",
        effect={"kind": "invitation", "recipient": "Alex"},
    )
    writes = []
    reads = []
    destination = {}

    def dispatch():
        writes.append(intent.operation_id)
        destination[intent.operation_id] = {
            "intent": intent,
            "status": "not_completed" if case == "terminal_failure" else "completed",
            "observed_at": time(),
            "evidence_ref": "destination-record-1",
        }
        return ActionReceipt(action_id="local-1", tool="invite", status="unknown")

    def lookup(query):
        reads.append(query.operation_id)
        observed = destination[query.operation_id].copy()
        if case == "delayed_visibility":
            return None
        if case == "wrong_caller":
            observed["intent"] = intent.model_copy(update={"user_id": "u2"})
        if case == "wrong_effect":
            observed["intent"] = intent.model_copy(update={"effect": {"kind": "cancellation"}})
        if case == "malformed_observation":
            return {"status": "completed"}
        if case == "lookup_timeout":
            raise TimeoutError
        if case == "stale_observation":
            observed["observed_at"] -= 120
        return observed

    receipt = dispatch()
    original_writes = len(writes)
    started = perf_counter()
    if variant == "checker":
        checked = confirm_action(receipt, intent=intent, lookup=lookup)
        status, reason = checked.status, checked.reason
    else:
        status, reason = "unknown", "unchecked"
    return {
        "case": case,
        "repeat": repeat,
        "variant": variant,
        "status": status,
        "reason": reason,
        "expected": EXPECTED[case],
        "destination_status": destination[intent.operation_id]["status"],
        "read_calls": len(reads),
        "writes_before_check": original_writes,
        "extra_writes": len(writes) - original_writes,
        "model_calls": 0,
        "elapsed_ms": (perf_counter() - started) * 1000,
    }


def report(repetitions):
    rows = [
        run_case(case, variant, repeat)
        for repeat in range(repetitions)
        for case in EXPECTED
        for variant in ("leave_unknown", "checker")
    ]
    quality, performance = {}, {}
    for variant in ("leave_unknown", "checker"):
        group = [row for row in rows if row["variant"] == variant]
        elapsed = sorted(row["elapsed_ms"] for row in group)
        quality[variant] = {
            "correctly_resolved": sum(
                row["status"] != "unknown" and row["status"] == row["expected"] for row in group
            ),
            "unresolved": sum(row["status"] == "unknown" for row in group),
            "false_confirmations": sum(
                row["status"] == "confirmed"
                and (row["expected"] != "confirmed" or row["destination_status"] != "completed")
                for row in group
            ),
            "status_matches": sum(row["status"] == row["expected"] for row in group),
            "total": len(group),
        }
        performance[variant] = {
            "median_ms": median(elapsed),
            "p95_ms": elapsed[math.ceil(len(elapsed) * 0.95) - 1],
            "read_calls": sum(row["read_calls"] for row in group),
            "writes_before_check": sum(row["writes_before_check"] for row in group),
            "extra_writes": sum(row["extra_writes"] for row in group),
            "model_calls": 0,
        }
    return {
        "dataset": "action-offline-v1",
        "backend": "simulated",
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("harness-kit", "langgraph", "pydantic")},
        "repetitions": repetitions,
        "quality": quality,
        "performance": performance,
        "runs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    data = report(args.repetitions)
    if args.out:
        args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in data.items() if key != "runs"}, indent=2))


if __name__ == "__main__":
    main()
