"""Execute an existing notebook's code cells locally and save a copy with the real captured outputs.

nbclient/jupyter are not installed in this environment, so this documented harness runs the code
cells in order in one namespace (matplotlib Agg), captures stdout/stderr and IPython-style
display(Markdown/Image) calls, and writes `<name>.executed.ipynb` next to the source. The source
notebook is not modified. No output is fabricated: every output comes from this execution.

Usage: python scripts/execute_notebook_local.py notebooks/02_METRIX_v1_results.ipynb
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import sys
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(path):
    src = Path(path).resolve()
    nb = json.loads(src.read_text(encoding="utf-8"))
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    import matplotlib
    matplotlib.use("Agg")

    current = []

    class Markdown:
        def __init__(self, data):
            self.data = data

    class Image:
        def __init__(self, filename=None, data=None):
            self.bytes = Path(filename).read_bytes() if filename else data

    def display(*objs):
        for o in objs:
            if isinstance(o, Markdown):
                current.append({"output_type": "display_data", "metadata": {},
                                "data": {"text/markdown": o.data, "text/plain": "<Markdown>"}})
            elif isinstance(o, Image):
                current.append({"output_type": "display_data", "metadata": {},
                                "data": {"image/png": base64.b64encode(o.bytes).decode(), "text/plain": "<Image>"}})
            else:
                current.append({"output_type": "display_data", "metadata": {}, "data": {"text/plain": repr(o)}})

    # Provide display(Markdown/Image) capture. If a real IPython is installed, only its display
    # submodule functions are shadowed for capture; otherwise a minimal stand-in package is used.
    try:
        import IPython  # noqa: F401
        import IPython.display as ipd
    except ImportError:
        ipy = types.ModuleType("IPython")
        ipy.version_info = (0, 0)
        ipy.get_ipython = lambda: None
        ipd = types.ModuleType("IPython.display")
        ipy.display = ipd
        sys.modules["IPython"] = ipy
        sys.modules["IPython.display"] = ipd
    ipd.Markdown, ipd.Image, ipd.display = Markdown, Image, display
    import matplotlib.pyplot as plt

    # Intercept `pip install` calls made by notebook setup cells: this harness must not modify any
    # Python environment. The package is importable from ./src (added to sys.path above). Every
    # intercepted call is recorded in the notebook metadata.
    import subprocess
    intercepted = []
    _real_run = subprocess.run

    def _guarded_run(cmd, *a, **k):
        if isinstance(cmd, (list, tuple)) and "pip" in [str(c) for c in cmd] and "install" in [str(c) for c in cmd]:
            intercepted.append(" ".join(str(c) for c in cmd))
            print("[harness] pip install intercepted (no environment change): " + " ".join(str(c) for c in cmd[2:]))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return _real_run(cmd, *a, **k)

    subprocess.run = _guarded_run
    ns = {"__name__": "__main__"}
    n = 0
    errors = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        n += 1
        current.clear()
        buf_out, buf_err = io.StringIO(), io.StringIO()
        code = "".join(cell["source"])
        try:
            with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                exec(compile(code, f"<cell {n}>", "exec"), ns)
            err = None
        except Exception as exc:  # recorded, not hidden
            errors += 1
            err = {"output_type": "error", "ename": type(exc).__name__, "evalue": str(exc),
                   "traceback": traceback.format_exc().splitlines()}
        outs = []
        if buf_out.getvalue():
            outs.append({"output_type": "stream", "name": "stdout", "text": buf_out.getvalue()})
        if buf_err.getvalue():
            outs.append({"output_type": "stream", "name": "stderr", "text": buf_err.getvalue()})
        for num in plt.get_fignums():  # figures shown by the cell (Agg backend: plt.show() is a no-op)
            fb = io.BytesIO()
            plt.figure(num).savefig(fb, format="png", dpi=100, bbox_inches="tight")
            current.append({"output_type": "display_data", "metadata": {},
                            "data": {"image/png": base64.b64encode(fb.getvalue()).decode(), "text/plain": "<Figure>"}})
        plt.close("all")
        outs.extend(current)
        if err:
            outs.append(err)
        cell["outputs"] = outs
        cell["execution_count"] = n
    nb.setdefault("metadata", {})["metrix_local_execution"] = {
        "harness": "scripts/execute_notebook_local.py", "python": sys.version.split()[0],
        "code_cells": n, "errors": errors, "intercepted_pip_install": intercepted}
    dst = src.with_name(src.stem + ".executed.ipynb")
    dst.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{dst.name}: {n} code cells executed, {errors} errors")
    return errors


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1]) else 0)
