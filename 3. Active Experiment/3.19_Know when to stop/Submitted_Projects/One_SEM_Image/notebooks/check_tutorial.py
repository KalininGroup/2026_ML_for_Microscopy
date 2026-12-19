"""Validate and execute a project notebook without modifying the source notebook."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import nbformat  # type: ignore[import-not-found]
from nbclient import NotebookClient  # type: ignore[import-not-found]

PLOTS = {"Start_here": 8, "Challenge_3_19": 6, "Scale_decision": 11}


def execute(root: Path, out: Path, *, name: str = "Challenge_3_19", full: bool = False) -> None:
    """Check cell order, imports and visible results in an independent kernel.

    Args:
        root: Directory containing the notebooks, source and study data.
        out: Fresh path for the executed copy.
        name: Notebook stem.
        full: Refit both starter thresholds in the training-library notebook.

    Raises:
        FileExistsError: The output path is occupied.
        ValueError: The notebook layout or its execution differs from the walkthrough.
    """
    if out.exists():
        raise FileExistsError(out)
    if name not in PLOTS or (full and name != "Challenge_3_19"):
        raise ValueError("Choose a project notebook. Only Challenge_3_19 can refit the baselines.")

    file = root / "notebooks" / f"{name}.ipynb"
    book = nbformat.read(file, as_version=4)
    nbformat.validate(book)
    code = [cell for cell in book.cells if cell.cell_type == "code"]
    if not code or book.cells[0].cell_type != "code":
        raise ValueError("The first cell must load the dependencies.")
    for cell in code[1:]:
        tree = ast.parse(cell.source)
        if any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(tree)):
            raise ValueError("Move imports to the first cell.")
    if full:
        switch = "RERUN_STARTER = False"
        if code[0].source.count(switch) != 1:
            raise ValueError("Missing or repeated starter switch")
        code[0].source = code[0].source.replace(switch, "RERUN_STARTER = True")

    client = NotebookClient(
        book,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(file.parent)}},
    )
    executed = client.execute()
    counts = [cell.execution_count for cell in executed.cells if cell.cell_type == "code"]
    images = sum(
        "image/png" in output.get("data", {})
        for cell in executed.cells
        for output in cell.get("outputs", [])
    )
    if counts != list(range(1, len(code) + 1)) or images != PLOTS[name]:
        raise ValueError(
            f"Unexpected execution order or figure count for {name}: {counts}, {images}"
        )
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("x", encoding="utf-8") as handle:
        nbformat.write(executed, handle)
    print(f"{name} ran {len(counts)} cells and produced {images} plots. Output {out}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    cli.add_argument("--notebook", choices=tuple(PLOTS), default="Challenge_3_19")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--full", action="store_true", help="Refit both Challenge_3_19 thresholds.")
    args = cli.parse_args()
    execute(args.root.resolve(), args.out, name=args.notebook, full=args.full)
