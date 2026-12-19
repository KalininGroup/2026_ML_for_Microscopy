"""Run scripts/ml_sweep.py with another WebGL back end (page.py is not changed: Playwright's launch is wrapped).
Usage: ml_sweep_gl.py <angle backend: swiftshader|gl|vulkan|metal> <ml_sweep args...>"""
import sys, runpy
from playwright.sync_api._generated import BrowserType
backend = sys.argv.pop(1)
_launch = BrowserType.launch


def launch(self, *a, **kw):
    args = [x for x in kw.get("args", []) if not x.startswith("--use-angle") and not x.startswith("--use-gl")]
    args += [f"--use-angle={backend}"] + (["--enable-unsafe-swiftshader"] if backend == "swiftshader" else [])
    kw["args"] = args
    print("browser args", args, flush=True)
    return _launch(self, *a, **kw)


BrowserType.launch = launch
sys.argv[0] = "scripts/ml_sweep.py"
runpy.run_path("scripts/ml_sweep.py", run_name="__main__")
