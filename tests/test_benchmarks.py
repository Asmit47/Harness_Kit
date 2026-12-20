import json
import subprocess
import sys
from pathlib import Path


def test_benchmark_records_every_harness_and_baseline(tmp_path):
    output = tmp_path / "metrics.json"
    subprocess.run(
        [sys.executable, "-m", "benchmarks.run", "--cases", "1", "--out", str(output)],
        cwd=Path(__file__).resolve().parent.parent,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    data = json.loads(output.read_text())
    assert len(data["runs"]) == len(data["summary"]) == 8
    assert all(group["passed"] == 1 for group in data["summary"].values())
    assert data["summary"]["personal/harness"]["quality_signals"]["approval_flow_passed"] == {
        "total": 1,
        "observed_cases": 1,
    }


def test_evidence_benchmark_reports_offline_verdicts_and_calls(tmp_path):
    output = tmp_path / "evidence.json"
    subprocess.run(
        [sys.executable, "-m", "benchmarks.evidence", "--out", str(output)],
        cwd=Path(__file__).resolve().parent.parent,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    data = json.loads(output.read_text())
    assert data["model"] == "scripted"
    assert data["quality"]["checker"]["correct"] == data["quality"]["checker"]["total"] == 6
    assert data["quality"]["checker"]["false_support"] == 0
    assert data["quality"]["checker"]["conflicts_with_both_sources"] == 1
    assert data["quality"]["quote_only"]["false_support"] == 4
    assert data["draft_coverage"] == {
        "expected_claims": 2,
        "missed_claims": 0,
        "extra_claims": 0,
        "status": "completed",
    }
    assert data["performance"]["checker"]["model_calls"] == 5
    assert data["performance"]["checker"]["tool_calls"] == 0
    assert data["performance"]["quote_only"]["model_calls"] == 0


def test_action_benchmark_reports_safe_outcomes_and_read_counts(tmp_path):
    output = tmp_path / "action.json"
    subprocess.run(
        [sys.executable, "-m", "benchmarks.action", "--out", str(output)],
        cwd=Path(__file__).resolve().parent.parent,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    data = json.loads(output.read_text())
    assert data["backend"] == "simulated"
    assert data["quality"]["checker"] == {
        "correctly_resolved": 2,
        "unresolved": 6,
        "false_confirmations": 0,
        "status_matches": 8,
        "total": 8,
    }
    assert data["quality"]["leave_unknown"]["unresolved"] == 8
    assert data["performance"]["checker"]["read_calls"] == 8
    for variant in ("leave_unknown", "checker"):
        assert data["performance"][variant]["extra_writes"] == 0
        assert data["performance"][variant]["model_calls"] == 0


def test_extract_and_check_benchmark_reports_false_acceptances_and_cost(tmp_path):
    output = tmp_path / "extract-and-check.json"
    subprocess.run(
        [sys.executable, "-m", "benchmarks.extract_and_check", "--out", str(output)],
        cwd=Path(__file__).resolve().parent.parent,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    data = json.loads(output.read_text())
    assert data["model"] == "scripted"
    for variant, false_acceptances, exact_spans, calls in [
        ("structured_call", 3, 1, 6),
        ("extraction", 2, 2, 6),
        ("extract_and_check", 0, 2, 10),
    ]:
        assert data["quality"][variant]["false_acceptances"] == false_acceptances
        assert data["quality"][variant]["correct_values_with_exact_spans"] == exact_spans
        assert data["performance"][variant]["model_calls"] == calls
        assert data["performance"][variant]["tool_calls"] == 0
