"""Teodora's S3-a_fused_roma_best (S3-a) as an app algorithm. The other .py files in this folder are hers, copied from branch
teodora/s3-all-tasks (commit 55bd146, experiments/S3-a_fused_roma_best/code/). Edits for the solver rules
(bench/tests/test_solvers_static.py): her scripts write the PLY with plyio.py (same ASCII point-cloud layout as the
twin's writer, which solvers may not import), and one docstring sentence reworded. teo_run.py runs her acquisition, matching and model scripts
on the app's session; this file only sets her S3-a_fused_roma_best settings (from her run_best.py).

Model: her sphere fit (spheres.py): circles in all 28 InLens views, sphere centres triangulated with the stage
cameras, refined on the rims, hidden spheres searched, flat substrate, only surface seen from the scored directions.
No RoMa matching. Her result: F 0.938, score 0.704 on seed 3 (harness clock, 597 s); F 0.929 on seed 4."""
from pathlib import Path

HERE = Path(__file__).resolve().parent


class S3aFusedRomaBest:
    name = "s3a_fused_roma_best"
    label = "S3-a_fused_roma_best"
    tasks = ("S3-a",)
    params = {
        "tilts": "0,10,20,30,40,50,60",     # tilt angles (deg), each at rotations 0, 90, 180, 270
        "scanrate": 9,                      # scan rate of the views (her focus search uses 5)
    }

    def solve(self, ep, params):
        import sys
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        import teo_run
        tilts = teo_run.parse_angles(params["tilts"], "tilts")
        data = Path(ep.workdir) / "series"
        progress = getattr(ep, "progress", None)
        teo_run.acquire(ep, data, tilts, (0, 90, 180, 270), int(params["scanrate"]),
                        ((8.0, 9), (2.0, 9), (0.5, 9)))
        if progress:
            progress("fitting spheres")
        path = Path(ep.workdir) / "spheres_model.ply"
        teo_run.run(HERE, "spheres.py", data, path)
        ep.log("model", tilts=tilts, scanrate=int(params["scanrate"]))
        return {"model_path": str(path)}


SOLVER = S3aFusedRomaBest()
