"""Teodora's S3-d_best (S3-d) as an app algorithm. The other .py files in this folder are hers, copied from branch
teodora/s3-all-tasks (commit 55bd146, experiments/S3-d_best/code/). Edits for the solver rules
(bench/tests/test_solvers_static.py): her scripts write the PLY with plyio.py (same ASCII point-cloud layout as the
twin's writer, which solvers may not import). teo_run.py runs her acquisition, matching and model scripts
on the app's session; this file only sets her S3-d_best settings (from her run_best.py).

Model: the S3-b method with her S3-d settings (vote cell 0.015 um, point cell 0.007 um), then gaps filled with
fitted spheres and a flat substrate (fill.py, gap 0.025 um). Her result: F 0.898, score 0.674 on seed 3 (harness
clock, 597 s)."""
from pathlib import Path

HERE = Path(__file__).resolve().parent


class S3dBest:
    name = "s3d_best"
    label = "S3-d_best"
    tasks = ("S3-d",)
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
        if progress:
            progress("loading the RoMa matcher")
        m = teo_run.Matcher(data)
        teo_run.acquire(ep, data, tilts, (0, 90, 180, 270), int(params["scanrate"]), ((8.0, 9), (2.0, 9), (0.5, 9)), on_view=m.put)
        if progress:
            progress("finishing the RoMa matches")
        m.finish()
        env = dict(AVG="0", CELL="0.007", MINDT="0", MAXDT="10", NOINLENS="0", EXTRA="")
        roma = Path(ep.workdir) / "roma_model.ply"
        if progress:
            progress("fusing the matches")
        teo_run.run(HERE, "fuse_roma.py", data, roma, "1.0", "0.1", "2", "0.015", env=env)
        path = Path(ep.workdir) / "filled_model.ply"
        if progress:
            progress("filling gaps with fitted spheres")
        teo_run.run(HERE, "fill.py", roma.with_suffix(".npy"), path, "0.025")
        ep.log("model", tilts=tilts, scanrate=int(params["scanrate"]))
        return {"model_path": str(path)}


SOLVER = S3dBest()
