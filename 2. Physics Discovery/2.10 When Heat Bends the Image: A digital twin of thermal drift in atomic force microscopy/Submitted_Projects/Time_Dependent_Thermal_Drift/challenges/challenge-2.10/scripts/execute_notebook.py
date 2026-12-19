"""Execute notebooks/walkthrough.ipynb in place with nbclient (no CLI shim needed).

Run from the project root after `python run.py --all`:
    python scripts/execute_notebook.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    path = ROOT / "notebooks" / "walkthrough.ipynb"
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    )
    client.execute()
    nbformat.write(nb, path)
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error"]
    print(f"Executed {path.relative_to(ROOT)}: {len(nb.cells)} cells, errors={len(errors)}, size={path.stat().st_size/1024:.1f} KB")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
