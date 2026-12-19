#!/usr/bin/env python3
"""Execute the V7 notebook and preserve its cell outputs.

Install the supplied environment first, then run:
    python run_v7.py "STEM_Crystal_Reconstruction_V7(3).ipynb"

The notebook's settings control validation, test scoring and output paths.
Default V7 prediction output: results_v7/STEM_2_8_V7.csv.zip
"""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path, help="Path to the final V7 .ipynb file")
    parser.add_argument(
        "--kernel", default="python3",
        help="Installed Jupyter kernel name (default: python3)",
    )
    args = parser.parse_args()
    notebook = args.notebook.expanduser().resolve()
    if not notebook.is_file() or notebook.suffix.lower() != ".ipynb":
        parser.error("Provide the path to an existing .ipynb file.")
    if importlib.util.find_spec("nbconvert") is None:
        parser.error("Install nbconvert in this environment: python -m pip install nbconvert")

    try:
        content = json.loads(notebook.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        parser.error(f"Cannot read notebook: {error}")
    if content.get("nbformat") != 4 or not isinstance(content.get("cells"), list):
        parser.error("Expected a version-4 Jupyter notebook.")

    # A fresh numbered destination preserves earlier executed notebooks.
    output_stem = notebook.stem + "_executed"
    destination = notebook.with_name(output_stem + ".ipynb")
    number = 2
    while destination.exists():
        destination = notebook.with_name(f"{output_stem}_{number}.ipynb")
        number += 1

    command = [
        sys.executable, "-m", "nbconvert",
        "--to", "notebook",
        "--execute", str(notebook),
        "--ExecutePreprocessor.timeout=-1",
        f"--ExecutePreprocessor.kernel_name={args.kernel}",
        "--output", destination.name,
        "--output-dir", str(notebook.parent),
    ]
    print(f"Executing {notebook.name}", flush=True)
    print(f"Working directory: {notebook.parent}", flush=True)
    print("The notebook controls data loading, scoring and result filenames.", flush=True)
    print("Execution may take several minutes. Errors will stop the run.", flush=True)
    result = subprocess.run(command, cwd=str(notebook.parent))
    if result.returncode:
        print("Notebook execution failed. Review the cell traceback above.", file=sys.stderr)
        return result.returncode
    if not destination.is_file():
        print("Execution returned without the expected output notebook.", file=sys.stderr)
        return 1
    print(f"Executed notebook saved to: {destination}")
    print(f"Default V7 results folder: {notebook.parent / 'results_v7'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
