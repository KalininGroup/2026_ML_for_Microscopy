"""Run all analysis cells offline and regenerate outputs without editing the notebook."""

import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ.setdefault("MPLBACKEND", "Agg")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"

    import nbformat
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    book = nbformat.read(ROOT / "PulseMap.ipynb", as_version=4)
    nbformat.validate(book)
    # Use one fresh IPython namespace so successive cells share the model state.
    shell = InteractiveShell.instance()
    start = time.monotonic()
    count = 0
    for index, cell in enumerate(book.cells, start=1):
        if cell.cell_type != "code":
            continue
        with capture_output(stdout=True, stderr=False, display=True):
            result = shell.run_cell(cell.source, store_history=False)
        if not result.success:
            print(f"Failed in notebook cell {index}", file=sys.stderr)
            result.raise_error()
        count += 1
    print(f"Executed {count} code cells in {time.monotonic() - start:.1f} s.")
    print("Results saved in outputs/tables and outputs/figures.")


if __name__ == "__main__":
    main()
