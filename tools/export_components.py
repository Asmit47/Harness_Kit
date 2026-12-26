"""Build independent component folders and ZIP archives from maintained source."""

import argparse
import re
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "harness_kit"
COMMON = {
    "runtime.py": "_support",
    "components/_attachment.py": "_attachment",
}
COMPONENTS = {
    "evidence_checker": (
        "evidence",
        {
            "components/evidence.py": "checker",
            "components/evidence_attachment.py": "_evidence",
            "components/_judgment.py": "_judgment",
        },
        (
            "from ._evidence import attach_evidence as attach, evidence_check",
            "from .checker import EvidenceClaim, EvidenceResult, EvidenceSource, acheck_evidence, check_evidence",
        ),
    ),
    "action_confirmation": (
        "action",
        {
            "_action_receipt.py": "_action_receipt",
            "components/action.py": "checker",
            "components/action_attachment.py": "_action",
        },
        (
            "from ._action import attach_action as attach, action_check",
            "from .checker import ActionConfirmation, ActionIntent, ActionObservation, ActionReceipt",
            "from .checker import aconfirm_action, confirm_action",
        ),
    ),
    "extract_and_check": (
        "extract_and_check",
        {
            "_extraction.py": "_extraction",
            "components/extract.py": "checker",
            "components/extract_attachment.py": "_extract",
            "components/_judgment.py": "_judgment",
        },
        (
            "from ._extract import attach_extraction as attach, extract_check",
            "from ._extraction import Document, ExtractionConfig",
            "from .checker import ExtractAndCheckResult, aextract_and_check, extract_and_check",
        ),
    ),
    "rubric_checker": (
        "rubric",
        {
            "_rubric.py": "_rubric",
            "components/rubric.py": "checker",
        },
        (
            "from ._rubric import Finding",
            "from .checker import RubricResult, acheck_rubric, attach_rubric as attach, check_rubric, rubric_check",
        ),
    ),
}
RELATIVE_IMPORT = re.compile(r"^(from )(\.+)([\w.]+)( import )", re.MULTILINE)


def copy_module(path: str, modules: dict[str, str]) -> str:
    def relocate(match: re.Match[str]) -> str:
        imported = Path(path).parents[len(match[2]) - 1] / match[3].replace(".", "/")
        imported_path = imported.with_suffix(".py").as_posix()
        if imported_path not in modules:
            raise ValueError(f"{path} imports {imported_path}, which is missing from the download")
        return f"from .{modules[imported_path]} import "

    return RELATIVE_IMPORT.sub(relocate, (SOURCE / path).read_text(encoding="utf-8"))


def export(destination: Path, name: str) -> Path:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = project["version"]
    pydantic = next(
        requirement for requirement in project["dependencies"] if requirement.startswith("pydantic")
    )
    guide, specific, imports = COMPONENTS[name]
    modules = {**COMMON, **specific}
    package_imports = (
        "from ._attachment import attach_checks",
        "from ._support import Limits, ModelReply, ModelRequest",
        *imports,
    )
    public = [
        item.split(" as ")[-1]
        for line in package_imports
        for item in line.split(" import ", 1)[1].split(", ")
    ]
    init = "\n".join(package_imports)
    documentation = ROOT / f"docs/components/{guide}"
    files = {
        "__init__.py": f"{init}\n\n__version__ = {version!r}\n__all__ = {public!r}\n",
        **{f"{module}.py": copy_module(path, modules) for path, module in modules.items()},
        "COMPONENT.md": (documentation / "COMPONENT.md").read_text(encoding="utf-8"),
        "example.py": (documentation / "example.py").read_text(encoding="utf-8"),
        "requirements.txt": pydantic + "\n",
        "LICENSE": (ROOT / "LICENSE").read_text(encoding="utf-8"),
    }
    component = destination / name
    component.mkdir(parents=True, exist_ok=True)
    archive = destination / f"{name}-{version}.zip"
    with ZipFile(archive, "w") as zipped:
        for filename, content in files.items():
            (component / filename).write_text(content, encoding="utf-8")
            zipped.writestr(ZipInfo(f"{name}/{filename}"), content, compress_type=ZIP_DEFLATED)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    parser.add_argument("--component", choices=tuple(COMPONENTS))
    args = parser.parse_args()
    for component in [args.component] if args.component else COMPONENTS:
        print(export(args.output, component))
