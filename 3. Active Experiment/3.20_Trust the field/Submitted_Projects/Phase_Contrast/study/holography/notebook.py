"""Execute the shipped deterministic notebook in a fresh local kernel over IPC."""
import asyncio
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path


def rerun(output):
    root = Path(__file__).resolve().parents[1]
    target = Path(output).absolute()
    if target.suffix != ".ipynb" or target.exists() or target.is_symlink():
        raise ValueError("Choose a new .ipynb output file.")
    if os.name != "posix":
        raise ValueError("This runner uses local POSIX IPC. Open Replay.ipynb in Jupyter on other systems.")

    original = json.loads((root / "Replay.ipynb").read_text(encoding="utf-8"))
    for cell in original["cells"]:
        if cell["cell_type"] == "code":
            cell.update(execution_count=None, outputs=[])
    with tempfile.TemporaryDirectory(prefix="holo-notebook-") as temp:
        scratch = Path(temp)
        home, work = scratch / "home", scratch / "work"
        home.mkdir()
        work.mkdir()
        for name in ("holography", "science/data", "evidence/recovery/aggregates"):
            shutil.copytree(root / name, work / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        # Use a fresh home, no caller IPython startup files, no network kernels.
        local = dict(HOME=home, JUPYTER_DATA_DIR=home/"data", JUPYTER_PATH=home/"data",
                     JUPYTER_RUNTIME_DIR=home/"runtime", JUPYTER_CONFIG_DIR=home/"config",
                     IPYTHONDIR=home/"ipy", MPLCONFIGDIR=home/"mpl", XDG_CACHE_HOME=home/"cache",
                     PYDEVD_DISABLE_FILE_VALIDATION="1")
        prev = {k: os.environ.get(k) for k in local}
        original_cwd = Path.cwd()
        try:
            os.environ.update({k: str(v) for k, v in local.items()})
            os.chdir(work)
            report = _launch(original, home, work)
        finally:
            os.chdir(original_cwd)
            for name, val in prev.items():
                if val is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = val
    with target.open("x", encoding="utf-8") as stream:
        json.dump(original, stream, indent=1, ensure_ascii=False)
    return report


def _launch(source, home, work):
    try:
        import ipykernel
        import matplotlib.font_manager
        import nbformat
        from nbclient import NotebookClient
        from jupyter_client import AsyncKernelManager
    except ImportError as e:
        raise ValueError("Use the complete notebook environment listed in README.md.") from e

    stub = home / "kernel.py"
    stub.write_text("""import os, runpy, socket, sys
def disable_internet(event, args):
    if event in ("socket.getaddrinfo", "socket.gethostbyname"):
        raise RuntimeError("No DNS lookups in the offline notebook.")
    if event in ("socket.connect", "socket.bind") and args[0].family in (socket.AF_INET, socket.AF_INET6):
        raise RuntimeError("Only local IPC is enabled for the notebook.")
sys.addaudithook(disable_internet)
sys.path.append(os.getcwd())
runpy.run_module("ipykernel_launcher",run_name="__main__",alter_sys=True)
""", encoding="utf-8")
    spec = home / "data/kernels/local-holography"
    spec.mkdir(parents=True, exist_ok=True)
    (spec / "kernel.json").write_text(json.dumps(dict(
        display_name="Offline holography", language="python",
        argv=[sys.executable, "-IB", str(stub), "-f", "{connection_file}", "--HistoryManager.enabled=False"]
    )), encoding="utf-8")
    manager = AsyncKernelManager(kernel_name="local-holography", transport="ipc",
                                 ip="holo-bus", cache_ports=False, connection_file=str(home/"connection.json"))
    for i, key in enumerate(("shell", "control", "iopub", "stdin", "hb"), 1):
        setattr(manager, key + "_port", i)
    notebook = nbformat.reads(json.dumps(source), as_version=4)
    nbformat.validate(notebook)
    if manager.transport != "ipc" or manager.cache_ports:
        raise ValueError("Failed to select local IPC.")
    try:
        client = NotebookClient(notebook, km=manager, timeout=120, allow_errors=False, record_timing=False)
        client.execute(cwd=str(work), cleanup_kc=True)
    finally:
        if manager.has_kernel:
            asyncio.run(manager.shutdown_kernel(now=True))

    n = figures = tables = 0
    for original, new in zip(source["cells"], notebook.cells, strict=True):
        if new.source != "".join(original["source"]):
            raise ValueError("Notebook source changed during replay.")
        if new.cell_type != "code":
            continue
        n += 1
        if new.execution_count != n:
            raise ValueError("Unexpected execution order.")
        original["execution_count"] = n
        original["outputs"] = new.outputs
        for output in new.outputs:
            data = output.get("data", {})
            figures += "image/png" in data
            tables += "<table" in data.get("text/html", "")
    nbformat.validate(nbformat.reads(json.dumps(source), as_version=4))
    if (n, figures, tables) != (13, 5, 7):
        raise ValueError("Incomplete execution of the bundled replay.")
    return dict(executed_cells=n, figures=figures, tables=tables, transport="ipc")
