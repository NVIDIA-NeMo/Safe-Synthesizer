# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# dependencies = ["jupytext==1.19.1", "nbformat==5.10.4"]
# ///

"""Generate runnable notebooks from Jupytext sources without executing them."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jupytext
import nbformat

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "docs/notebook_source"
TUTORIALS = ROOT / "docs/tutorials"


def render_notebook(source: Path) -> str:
    """Serialize a source notebook with stable IDs and clean execution state."""
    notebook = jupytext.read(source, fmt="py:percent")
    notebook.metadata.pop("jupytext", None)
    for index, cell in enumerate(notebook.cells, start=1):
        cell.id = f"cell-{index}"
        cell.metadata.pop("lines_to_next_cell", None)
    return nbformat.writes(notebook)


def main() -> int:
    """Generate tutorial notebooks or check them without writing files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check for missing, stale, and orphaned notebooks.")
    args = parser.parse_args()
    sources = sorted(SOURCES.glob("*.py"))
    if not sources:
        print(f"No notebook sources found in {SOURCES.relative_to(ROOT)}.", file=sys.stderr)
        return 1

    expected = {TUTORIALS / f"{source.stem}.ipynb": render_notebook(source) for source in sources}
    orphaned = sorted(set(TUTORIALS.glob("*.ipynb")) - expected.keys())
    if orphaned:
        print("Remove or rename notebooks without a matching Jupytext source:", file=sys.stderr)
        for path in orphaned:
            print(f"  {path.relative_to(ROOT)}", file=sys.stderr)

    stale = [
        path for path, content in expected.items() if not path.is_file() or path.read_text(encoding="utf-8") != content
    ]
    if not args.check:
        for path in stale:
            path.write_text(expected[path], encoding="utf-8")
    elif stale:
        print("Missing or stale notebooks. Regenerate with mise run notebooks:convert.", file=sys.stderr)
        for path in stale:
            print(f"  {path.relative_to(ROOT)}", file=sys.stderr)
    return int(bool(orphaned or (args.check and stale)))


if __name__ == "__main__":
    sys.exit(main())
