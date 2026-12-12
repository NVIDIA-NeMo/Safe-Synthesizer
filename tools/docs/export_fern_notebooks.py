# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the Safe-Synthesizer tutorial notebooks to Fern MDX."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from fern_notebook import export_notebooks

ROOT = Path(__file__).resolve().parents[2]


def rewrite_link(match: re.Match[str]) -> str:
    """Keep notebook links independent of the selected Fern version."""
    target = match[1]
    if target.startswith(("https://", "http://", "#", "mailto:")):
        return match[0]
    path, sep, fragment = target.partition("#")
    if path.endswith(".ipynb"):
        path = f"/tutorials/{Path(path).stem}"
    elif path.endswith(".md"):
        path = "/" + path.removeprefix("../").removesuffix(".md")
    return f"]({path}{sep}{fragment})"


def rewrite_prose(source: str) -> str:
    """Adapt tutorial links and citations for the Fern page."""
    if "> Dataset citations:" in source:
        source = re.sub(r"^> ?", "", source, flags=re.MULTILINE)
    return re.sub(r"\]\(([^)]+)\)", rewrite_link, source)


def make_intro(path: Path) -> str:
    """Link to the runnable tutorial and its datasets."""
    source_url = f"https://github.com/NVIDIA-NeMo/Safe-Synthesizer/blob/main/docs/tutorials/{path.name}"
    return (
        f"[Open the runnable notebook on GitHub]({source_url}). Download the tutorial datasets from the same directory."
    )


if __name__ == "__main__":
    sys.exit(export_notebooks(ROOT / "docs/tutorials", rewrite_prose=rewrite_prose, make_intro=make_intro))
