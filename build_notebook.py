#!/usr/bin/env python3
"""Assemble benchmark.ipynb from the reviewable sources in notebook_cells/.

Each source file becomes one cell, in filename order:
  *.py -> code cell (must parse as Python on its own)
  *.md -> markdown cell

Usage:
    python build_notebook.py [--check]
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CELLS_DIR = ROOT / "notebook_cells"
NOTEBOOK_PATH = ROOT / "benchmark.ipynb"

KERNELSPEC = {
    "display_name": "Python 3",
    "name": "python3",
    "language": "python",
}
LANGUAGE_INFO = {
    "name": "python",
    "version": "3.11.0",
    "mimetype": "text/x-python",
    "codemirror_mode": {"name": "ipython", "version": 3},
    "pygments_lexer": "ipython3",
    "nbconvert_exporter": "python",
    "file_extension": ".py",
}


def split_source(text: str) -> list[str]:
    """nbformat stores source as a list of lines that keep their newlines."""
    if not text:
        return []
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def collect_sources() -> list[tuple[Path, str]]:
    entries = []
    for path in sorted(CELLS_DIR.iterdir()):
        if path.suffix.lower() not in {".py", ".md"}:
            continue
        entries.append((path, path.read_text(encoding="utf-8").rstrip("\n") + "\n"))
    entries.sort(key=lambda item: (
        0 if item[0].name == "00_intro.md" else
        1 if item[0].name.startswith("00a_") or item[0].name.startswith("00b_")
        or item[0].name.startswith("00c_") or item[0].name.startswith("00d_") else
        3 if item[0].name == "16_app.py" else 2,
        item[0].name,
    ))
    return entries


def build_notebook(entries: list[tuple[Path, str]]) -> dict:
    cells = []
    for index, (path, source) in enumerate(entries):
        cell_id = "cell-{:02d}-{}".format(index, path.stem.replace("_", "-"))
        if path.suffix.lower() == ".py":
            ast.parse(source, filename=str(path))
            title = ("Benchmark Lab controls" if path.name == "16_app.py"
                     else "Setup - {}".format(path.stem.replace("_", " ").title()))
            source = "#@title {}\n".format(title) + source
            cell = {
                "cell_type": "code",
                "execution_count": None,
                "id": cell_id,
                "metadata": {"tags": ["hide-input"], "cell_id": path.stem,
                             "cellView": "form"},
                "outputs": [],
                "source": split_source(source),
            }
        else:
            cell = {
                "cell_type": "markdown",
                "id": cell_id,
                "metadata": {"tags": [], "cell_id": path.stem},
                "source": split_source(source),
            }
        cells.append(cell)
    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "name": "benchmark.ipynb",
                "provenance": [],
                "toc_visible": True,
                "gpuType": "T4",
            },
            "kernelspec": KERNELSPEC,
            "language_info": LANGUAGE_INFO,
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return notebook


def main(argv: list[str]) -> int:
    entries = collect_sources()
    if not entries:
        print("no cell sources found in {}".format(CELLS_DIR), file=sys.stderr)
        return 1
    try:
        notebook = build_notebook(entries)
    except SyntaxError as exc:
        print("syntax error in {}: {}".format(exc.filename, exc), file=sys.stderr)
        return 1

    payload = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
    if "--check" in argv:
        if NOTEBOOK_PATH.is_file():
            current = NOTEBOOK_PATH.read_text(encoding="utf-8")
            status = "up to date" if current == payload else "OUT OF DATE"
            print("benchmark.ipynb: {}".format(status))
            return 0 if status == "up to date" else 2
        print("benchmark.ipynb missing")
        return 2

    NOTEBOOK_PATH.write_text(payload, encoding="utf-8", newline="\n")
    code_cells = sum(1 for c in notebook["cells"] if c["cell_type"] == "code")
    print("wrote {} ({} cells: {} code, {} markdown, {:.1f} KB)".format(
        NOTEBOOK_PATH.name, len(notebook["cells"]), code_cells,
        len(notebook["cells"]) - code_cells, len(payload) / 1024))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
