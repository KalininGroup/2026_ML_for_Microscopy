"""Teodora's S3 unified pipeline as an app algorithm. The other .py files in this folder are hers, copied from branch
teodora/s3-semtwin-fast (commit 074fc38, experiments/S3_unified/code/) with three edits for the solver rules
(bench/tests/test_solvers_static.py): two comments reworded, and solution.py writes its PLY itself instead of
importing the twin's 3-D scene module (same ASCII point-cloud layout). This file only adapts solve_s3 to the app.

Her solution.py loads PyTorch and the RoMa model when it is imported, so it is imported inside solve(), not at the
top: the app imports every solver.py just to list the algorithms, and that must stay fast.

Needs torch, romatch and open3d (see README.md). The first run downloads the RoMa and DINOv2 weights."""
import sys
from pathlib import Path

HERE = str(Path(__file__).resolve().parent)


def _her_solution():
    """Her solution.py, loaded by its path under its own module name: the team's hand-in is also called solution.py
    (the organisers' evaluator loads it as "solution"), so a plain `import solution` could pick up the wrong file."""
    import importlib.util
    name = "s3_unified_solution"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, str(Path(HERE) / "solution.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


class S3Unified:
    name = "s3_unified"
    label = "S3 3D"
    tasks = ("S3",)
    params = {
        "tilts": "0,10,20,30,40,50,60",     # tilt angles (deg), each at rotations 0, 90, 180, 270
        "scanrate": 9,                      # scan rate of the views (her focus search uses 5)
    }

    def solve(self, ep, params):
        tilts = tuple(int(float(x)) for x in str(params["tilts"]).split(",") if x.strip())
        if len(tilts) < 2:
            raise ValueError("tilts: give at least two angles, e.g. 0,10,20,30,40,50,60")
        progress = getattr(ep, "progress", None)
        if progress:
            progress("loading the RoMa matcher", planned_frames=4 * len(tilts))
        if HERE not in sys.path:
            sys.path.insert(0, HERE)                 # her modules import each other by plain name
        solution = _her_solution()                   # loads torch and RoMa (first run: downloads the weights)
        solution.TILTS = tilts
        solution.SCANRATE = int(params["scanrate"])
        path = ep.workdir / "model.ply"
        if progress:
            progress("acquiring %d views, matching while the stage moves" % (4 * len(tilts)),
                     planned_frames=4 * len(tilts))
        solution.solve_s3(ep.session, str(path))
        ep.log("model", tilts=list(tilts), scanrate=int(params["scanrate"]))
        return {"model_path": str(path)}


SOLVER = S3Unified()
