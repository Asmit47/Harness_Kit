"""Verify exported components with only the selected packages on the import path."""

import importlib.util
import subprocess
import sys
import sysconfig
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import pytest

COMPONENTS = ("action_confirmation", "evidence_checker", "extract_and_check", "rubric_checker")
SUBSETS = [
    subset for count in range(1, len(COMPONENTS) + 1) for subset in combinations(COMPONENTS, count)
]
BOOTSTRAP = """import runpy
import sys
sys.path[:0] = [".", sys.argv.pop(1)]
sys.argv[0] = "portable_case.py"
runpy.run_path("portable_case.py", run_name="__main__")
"""


@pytest.fixture(scope="module")
def archives(tmp_path_factory):
    destination = tmp_path_factory.mktemp("component-archives")
    exporter = Path(__file__).resolve().parents[1] / "tools/export_components.py"
    subprocess.run([sys.executable, str(exporter), "--output", str(destination)], check=True)
    return {name: next(destination.glob(f"{name}-*.zip")) for name in COMPONENTS}


@pytest.fixture(scope="module", params=["python", "langgraph"])
def host(request, tmp_path_factory):
    kind = request.param
    deps = tmp_path_factory.mktemp(f"{kind}-dependencies")
    if kind == "python":
        for name in (
            "pydantic",
            "pydantic_core",
            "typing_extensions",
            "typing_inspection",
            "annotated_types",
        ):
            spec = importlib.util.find_spec(name)
            location = Path(spec.origin)
            location = location.parent if spec.submodule_search_locations else location
            (deps / location.name).symlink_to(location, target_is_directory=location.is_dir())
    else:
        # Bypass .pth files and omit installed copies of Harness Kit.
        site_packages = Path(sysconfig.get_path("purelib"))
        for location in site_packages.iterdir():
            if (
                location.name.startswith(("harness_kit", "harness-kit"))
                or location.suffix == ".pth"
            ):
                continue
            (deps / location.name).symlink_to(location, target_is_directory=location.is_dir())
    return kind, deps


@pytest.mark.parametrize("components", SUBSETS, ids=["+".join(subset) for subset in SUBSETS])
def test_archives_work_in_all_component_combinations(archives, host, components, tmp_path):
    kind, deps = host
    for name in components:
        with ZipFile(archives[name]) as archive:
            archive.extractall(tmp_path)
    fixture = Path(__file__).with_name("portable_case.py")
    (tmp_path / fixture.name).write_bytes(fixture.read_bytes())
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", BOOTSTRAP, str(deps), kind, *components],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
