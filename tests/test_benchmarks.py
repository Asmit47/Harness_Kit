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
