"""Run ONE experiment (probe mode) on ONE task and ONE seed on the twin, and write the result as JSON.

An experiment is written by the factory's LLM to LEARN how the microscope behaves before (or while) it writes a
skill. Unlike a skill it may read the twin's ground truth, through the `truth()` function it is given; it is
never delivered. The twin is set up exactly as for a skill run (runner.setup) and reset afterwards.

    python probe_runner.py <experiment.py> <task> <seed> <out.json> [--port 7524] [--record DIR [--replay]]

The experiment file defines:  def experiment(microscope, truth, params): ...   (prints what it measured)

--record DIR: write down every step and picture of the experiment (recorder.py) into DIR, for viewer.py.
--replay: mark the record as a replay of an earlier run (the same experiment run again later on the same seed).
"""
import contextlib
import importlib.util
import io
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paths import MLM3 as ROOT  # noqa: E402,F401  (ROOT = the copied MLM3_Challenges bench)

from mlm3 import skills  # noqa: E402
import runner  # noqa: E402

TRUTH_KEYS = ("defocus_nm", "eucentricZ_um", "c2Aperture", "beamShift")


def particle(q, target=None):
    d = {"x_nm": round(float(q["x_nm"]), 1), "y_nm": round(float(q["y_nm"]), 1),
         "diameter_nm": round(float(q["equivalent_diameter_nm"]), 1), "aspect": round(float(skills._aspect(q)), 2)}
    if target is not None:
        d["target"] = bool(target)
    return d


def main():
    exp_file, task, seed, out_file = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 7524
    record = sys.argv[sys.argv.index("--record") + 1] if "--record" in sys.argv else None
    res = {"task": task, "seed": seed, "seconds": None, "error": None, "stdout": ""}
    m = None
    rec = None
    try:
        m = skills.connect(port)
        params, _, steps = runner.setup(m, task, seed)
        res["params"] = params
        res["setup_steps"] = steps
        p0 = m.specimen.stage.position                  # start of the view (the bench's check uses it too)
        cx, cy = float(p0.x or 0) * 1e9, float(p0.y or 0) * 1e9

        def truth():
            """The twin's hidden state now (ground truth): only experiments get this, never a skill.
            For the particle tasks also the true particles (nm, same frame as the stage): find_particles within
            3 µm of the start (all of them; `target` marks those matching the task's size/aspect),
            raster_count inside the region."""
            t = skills.metrics(m)
            out = {k: t.get(k) for k in TRUTH_KEYS}
            if task == "find_particles":
                lo, hi = params["size_nm"]
                alo, ahi = params["aspect"]
                ps = skills._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
                out["start_centre_nm"] = (cx, cy)
                out["particles"] = [particle(q, lo <= q["equivalent_diameter_nm"] <= hi
                                             and alo <= skills._aspect(q) <= ahi) for q in ps]
            if task == "raster_count":
                ps = skills._particles("Au_on_holey_carbon", *params["region_nm"])
                out["particles"] = [particle(q) for q in ps]
            return out

        # knobs reset_twin() does not touch: note them and put them back after the experiment
        try:
            saved = {"defocus": float(m.optics.focusing.tem.defocus), "mag": m.optics.magnification.value}
        except Exception:
            saved = {}
        spec = importlib.util.spec_from_file_location("experiment_under_test", exp_file)
        mod = importlib.util.module_from_spec(spec)
        buf = io.StringIO()
        scope = m
        if record:
            from recorder import Recorder, wrap
            rec = Recorder(record)
            scope = wrap(m, rec)
        t0 = time.time()
        try:
            with contextlib.redirect_stdout(buf):
                spec.loader.exec_module(mod)
                mod.experiment(scope, truth, params)
        except Exception:
            res["error"] = traceback.format_exc(limit=8)
        res["seconds"] = round(time.time() - t0, 1)
        res["stdout"] = buf.getvalue()[-60000:]
        if rec is not None:
            rec.save({"program": Path(exp_file).name, "task": task, "seed": seed, "params": params,
                      "start_centre_nm": [cx, cy], "replay": "--replay" in sys.argv,
                      "stdout": res["stdout"], "error": res["error"]})
    except Exception:
        res["error"] = (res["error"] or "") + "\n[bench error]\n" + traceback.format_exc(limit=8)
    finally:
        if m is not None:
            try:
                runner.reset_twin(m)      # leave the twin clean, whatever the experiment did
            except Exception:
                pass
            try:
                if "mag" in locals().get("saved", {}):
                    m.optics.magnification.value = saved["mag"]
                    m.optics.focusing.tem.defocus = saved["defocus"]
            except Exception:
                pass
    Path(out_file).write_text(json.dumps(res, default=float, indent=1))


if __name__ == "__main__":
    main()
