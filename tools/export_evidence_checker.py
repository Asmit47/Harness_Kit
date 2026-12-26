"""Build the copyable Evidence Checker folder and its ZIP archive."""

import argparse
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "harness_kit"


def export(destination: Path) -> Path:
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    component = destination / "evidence_checker"
    component.mkdir(parents=True, exist_ok=True)
    files = {
        "__init__.py": f'''"""Standalone Evidence Checker for Python agents."""

from ._attachment import attach_evidence as attach
from ._support import Limits, ModelReply, ModelRequest
from .checker import EvidenceClaim, EvidenceResult, EvidenceSource, acheck_evidence, check_evidence

__version__ = {version!r}
__all__ = [
    "attach", "check_evidence", "acheck_evidence", "EvidenceClaim", "EvidenceSource",
    "EvidenceResult", "Limits", "ModelReply", "ModelRequest",
]
''',
        "checker.py": (SOURCE / "components/evidence.py")
        .read_text(encoding="utf-8")
        .replace("from ..runtime import ", "from ._support import "),
        "_attachment.py": (SOURCE / "components/evidence_attachment.py")
        .read_text(encoding="utf-8")
        .replace("from ..runtime import ", "from ._support import ")
        .replace("from .evidence import ", "from .checker import "),
        "_support.py": (SOURCE / "runtime.py").read_text(encoding="utf-8"),
        "COMPONENT.md": (ROOT / "docs/components/evidence/COMPONENT.md").read_text(
            encoding="utf-8"
        ),
        "LICENSE": (ROOT / "LICENSE").read_text(encoding="utf-8"),
    }
    archive = destination / f"evidence_checker-{version}.zip"
    with ZipFile(archive, "w") as zipped:
        for name, content in files.items():
            (component / name).write_text(content, encoding="utf-8")
            zipped.writestr(
                ZipInfo(f"evidence_checker/{name}"), content, compress_type=ZIP_DEFLATED
            )
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    print(export(parser.parse_args().output))
