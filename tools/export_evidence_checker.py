"""Build the copyable Evidence Checker folder and its ZIP archive."""

import argparse
from pathlib import Path

from export_components import ROOT, export as export_component


def export(destination: Path) -> Path:
    return export_component(destination, "evidence_checker")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    print(export(parser.parse_args().output))
