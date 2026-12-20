"""Offline evidence fixtures and a quote-matching baseline."""

import argparse
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

from harness_kit import Limits
from harness_kit.components import EvidenceClaim, EvidenceReference, EvidenceSource, check_evidence

CLAIM = "The launch is Tuesday."
LIMITS = Limits(model_calls=4, tool_calls=0, seconds=60)
CASES = {
    "supported": ("The launch is Tuesday.",),
    "missing": (),
    "irrelevant": ("The rehearsal is Tuesday.",),
    "contradicted": ("The launch is Wednesday.",),
    "conflict": ("The launch is Tuesday.", "The launch is Wednesday."),
    "conditional": ("The launch could be Tuesday if testing finishes.",),
}
EXPECTED = {
    "supported": "supported",
    "missing": "unsupported",
    "irrelevant": "unsupported",
    "contradicted": "unsupported",
    "conflict": "uncertain",
    "conditional": "uncertain",
}


def scripted_verdict(case, claim, evidence):
    replies = {
        "supported": ("supported", "The notice identifies Tuesday as the launch date."),
        "irrelevant": ("unsupported", "The passage concerns the rehearsal."),
        "contradicted": ("unsupported", "The notice identifies Wednesday as the launch date."),
        "conflict": ("uncertain", "The notices give two dates for the same launch."),
        "conditional": ("uncertain", "The passage leaves the launch date conditional."),
    }
    verdict, reason = replies[case]
    return {
        "verdicts": [
            {
                "claim_id": claim.id,
                "verdict": verdict,
                "reason": reason,
                "evidence": [ref.model_dump() for ref in evidence],
            }
        ]
    }


def runs(repetitions):
    rows = []
    for case, passages in CASES.items():
        sources = [EvidenceSource(id=f"S{i}", text=text) for i, text in enumerate(passages, 1)]
        evidence = [EvidenceReference(source_id=source.id, quote=source.text) for source in sources]
        claim = EvidenceClaim(id="launch", text=CLAIM, evidence=evidence)
        source_text = {source.id: source.text for source in sources}

        def model(request):
            assert request.stage == "evidence.verify"
            return scripted_verdict(case, claim, evidence)

        for repeat in range(repetitions):
            started = perf_counter()
            baseline = (
                "supported"
                if claim.evidence
                and all(ref.quote in source_text.get(ref.source_id, "") for ref in claim.evidence)
                else "unsupported"
            )
            rows.append(
                {
                    "elapsed_ms": (perf_counter() - started) * 1000,
                    "variant": "quote_only",
                    "case": case,
                    "repeat": repeat,
                    "verdict": baseline,
                    "evidence_ids": sorted(source_text) if baseline == "supported" else [],
                    "status": "completed",
                    "errors": [],
                    "model_calls": 0,
                    "tool_calls": 0,
                    "retries": 0,
                }
            )
            started = perf_counter()
            result = check_evidence(model=model, claims=[claim], sources=sources, limits=LIMITS)
            elapsed_ms = (perf_counter() - started) * 1000
            verdict = result.verdicts[0] if result.verdicts else None
            rows.append(
                {
                    "elapsed_ms": elapsed_ms,
                    "variant": "checker",
                    "case": case,
                    "repeat": repeat,
                    "verdict": verdict.verdict if verdict else None,
                    "evidence_ids": [ref.source_id for ref in verdict.evidence] if verdict else [],
                    "status": result.status,
                    "errors": [issue.model_dump() for issue in result.errors],
                    "model_calls": result.metrics.model_calls,
                    "tool_calls": result.metrics.tool_calls,
                    "retries": result.metrics.retries,
                }
            )
    return rows


def draft_coverage():
    rehearsal = "The rehearsal is Monday."
    expected = {CLAIM, rehearsal}

    def model(request):
        if request.stage == "evidence.identify":
            return {"claims": [CLAIM, rehearsal]}
        raise AssertionError("No judgment needed for a draft with no sources")

    result = check_evidence(
        draft=f"{CLAIM} {rehearsal} Ready?", sources=[], model=model, limits=LIMITS
    )
    found = {verdict.text for verdict in result.verdicts}
    return {
        "expected_claims": len(expected),
        "missed_claims": len(expected - found),
        "extra_claims": len(found - expected),
        "status": result.status,
    }


def report(repetitions):
    rows = runs(repetitions)
    quality, performance = {}, {}
    for variant in ("quote_only", "checker"):
        group = [row for row in rows if row["variant"] == variant]
        elapsed = sorted(row["elapsed_ms"] for row in group)
        quality[variant] = {
            "correct": sum(row["verdict"] == EXPECTED[row["case"]] for row in group),
            "total": len(group),
            "coverage": sum(row["verdict"] is not None for row in group),
            "uncertain": sum(row["verdict"] == "uncertain" for row in group),
            "by_expected_verdict": {
                label: {
                    "correct": sum(
                        row["verdict"] == label for row in group if EXPECTED[row["case"]] == label
                    ),
                    "total": sum(EXPECTED[row["case"]] == label for row in group),
                }
                for label in ("supported", "unsupported", "uncertain")
            },
            "false_support": sum(
                row["verdict"] == "supported" and EXPECTED[row["case"]] != "supported"
                for row in group
            ),
            "conflicts_with_both_sources": sum(
                row["case"] == "conflict"
                and row["verdict"] == "uncertain"
                and set(row["evidence_ids"]) == {"S1", "S2"}
                for row in group
            ),
        }
        performance[variant] = {
            "median_ms": median(elapsed),
            "p95_ms": elapsed[math.ceil(len(elapsed) * 0.95) - 1],
            "model_calls": sum(row["model_calls"] for row in group),
            "tool_calls": sum(row["tool_calls"] for row in group),
            "retries": sum(row["retries"] for row in group),
            "budget_exhausted": sum(row["status"] == "budget_exhausted" for row in group),
        }
    return {
        "dataset": "evidence-offline-v1",
        "model": "scripted",
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("harness-kit", "langgraph", "pydantic")},
        "checker_limits": LIMITS.model_dump(),
        "repetitions": repetitions,
        "quality": quality,
        "draft_coverage": draft_coverage(),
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
