"""Run ONE skill file on ONE task and ONE seed on the twin, and write the result as JSON.

The factory starts this in a separate process, so a skill that crashes or hangs cannot take the factory down
(a hang is killed by the factory's timeout).

    python runner.py <skill.py> <task> <seed> <out.json> [--port 7524] [--params '{"size": 128}']
"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import MLM3 as ROOT, OUT  # noqa: E402,F401  (ROOT = the copied MLM3_Challenges bench)

from mlm3 import skills  # noqa: E402


def _start_truth(m) -> dict:
    """The twin's hidden state at the start (ground truth, for the failure report only; the skill never sees it)."""
    try:
        t = skills.metrics(m)
        return {k: t.get(k) for k in ("eucentricZ_um", "defocus_nm", "c2Aperture", "beamShift")}
    except Exception as ex:
        return {"error": str(ex)}


def _c2_centre(m):
    """The C2 aperture's true centre (metres), from the bench's misalignment number d (20 µm per unit): two +2 µm
    test steps give the offset vector exactly, since d^2 * 400 = ex^2 + ey^2 and (ex + 2)^2 - ex^2 = 4 ex + 4."""
    from autoscript_tem_microscope_client.structures import Point
    c2 = m.optics.aperture_mechanisms.C2
    p0 = c2.position
    d0 = skills.metrics(m)["c2Aperture"]
    e = []
    for dx, dy in ((2e-6, 0.0), (0.0, 2e-6)):
        c2.position = Point(p0.x + dx, p0.y + dy)
        d = skills.metrics(m)["c2Aperture"]
        e.append(((d * d - d0 * d0) * 400.0 - 4.0) / 4.0)          # µm
    c2.position = p0
    return p0.x - e[0] * 1e-6, p0.y - e[1] * 1e-6


def _c2_to(m, dx_um: float = 0.0, dy_um: float = 0.0) -> float:
    """Put the C2 aperture at (dx, dy) µm from its true centre (0, 0 = centred). Returns the misalignment."""
    from autoscript_tem_microscope_client.structures import Point
    cx, cy = _c2_centre(m)
    m.optics.aperture_mechanisms.C2.position = Point(cx + dx_um * 1e-6, cy + dy_um * 1e-6)
    return skills.metrics(m)["c2Aperture"]


def _c2_seeded_start(m, seed: int, lo_um: float = 5.0, hi_um: float = 20.0) -> float:
    """Move the C2 aperture to a seeded random offset (lo..hi µm, random direction) from its true centre."""
    import math
    import numpy as np
    rng = np.random.default_rng(seed * 7919 + 13)
    r, th = rng.uniform(lo_um, hi_um), rng.uniform(0.0, 2 * math.pi)
    return _c2_to(m, r * math.cos(th), r * math.sin(th))


def _height_to(m, error_um: float = 0.0):
    """Move stage Z so that the height error (true, factory side) becomes error_um."""
    from autoscript_tem_microscope_client.structures import StagePosition
    err_um = skills.metrics(m)["eucentricZ_um"]
    p = m.specimen.stage.position
    m.specimen.stage.absolute_move(StagePosition(x=p.x, y=p.y, z=(p.z or 0.0) + (error_um - err_um) * 1e-6,
                                                 a=0.0, b=0.0))


def reset_twin(m):
    """Put back what the bench's prepare() does not reset, so every run starts from the same, seeded state."""
    # Stage Z: the bench resets x, y and tilt but not Z, so Z moves of earlier (failed) skills piled up.
    try:
        from autoscript_tem_microscope_client.structures import StagePosition
        p = m.specimen.stage.position
        m.specimen.stage.absolute_move(StagePosition(x=p.x, y=p.y, z=0.0, a=0.0, b=0.0))
    except Exception:
        pass
    # Illumination: a probe that was killed (Ctrl+C in Git Bash skips its clean-up) once left the intensity at
    # crossover, so the next eucentric runs imaged the beam spot instead of the specimen. Wide beam, no shifts.
    try:
        from autoscript_tem_microscope_client.structures import Point
        m.optics.intensity = 0.0
        m.optics.deflectors.beam_shift = Point(0.0, 0.0)
        m.optics.deflectors.gun_shift = Point(0.0, 0.0)
    except Exception:
        pass
    # Focus knob: a crashed or killed skill can leave it anywhere (the height skill sets +30 µm for its measurement).
    try:
        m.optics.focusing.tem.defocus = 0.0
    except Exception:
        pass


# Real-world order of a session: the setup steps, then the work. Each task starts from what the solved skills of
# the steps before it really left on the twin (same seed for the whole chain: the bench's prepare() re-rolls the
# twin's hidden values from the seed, and with the same seed they stay the same, so earlier steps are not undone;
# checked 2026-12-16 on seed 600).
CHAIN = ["center_c2_aperture", "eucentric_height", "tem_autofocus"]
SOLVED = OUT
# FACTORY_START=jury (set by factory.py --start jury): the particle tasks start as in the jury's bench, whose default
# order runs them right after the C2 task. Only the C2 step runs before (its prepare() rolls a new height error and
# the C2 skill does not fix it), so the sample is usually far from its eucentric height and out of focus: the skill
# under test must check and fix height and focus itself. The setup tasks keep the real-world chain.
START = os.environ.get("FACTORY_START", "chain")


def _prepare(m, task, seed):
    """The bench's prepare() for one task; for C2 also our seeded start (the bench leaves the aperture where the
    previous program put it, so the start would depend on the run before: put it at a seeded 5-20 µm offset)."""
    params, truth = skills.prepare(m, task, seed)
    if task == "center_c2_aperture":
        truth["start"] = _c2_seeded_start(m, seed)
    return params, truth


def _run_solved(m, task, params):
    """Run the solved skill of an earlier step (printout hidden); returns its result dict."""
    spec = importlib.util.spec_from_file_location("setup_" + task, SOLVED / f"{task}.py")
    mod = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
        return mod.run(m, **params)


def setup(m, task, seed, scan=False):
    """Clean reset, then the setup steps before `task` in real-world order, then prepare() of `task`.
    Returns (params, truth, steps): `steps` lists each earlier step with its result (ok, seconds, check values).

    The earlier steps are done by their SOLVED skills, as on a real microscope (the chain). If one of them fails,
    the run starts from a bad state; the factory then does not count it against the skill under test.
    scan=True (seed scan only, no skill runs): the earlier steps are imitated with the truth instead (aperture
    centred, height correct): much faster, and the start values that the scan records are nearly the same."""
    reset_twin(m)
    steps = []
    earlier = CHAIN[:CHAIN.index(task)] if task in CHAIN else CHAIN
    if START == "jury" and task not in CHAIN:
        earlier = ["center_c2_aperture"]
    if scan:
        if earlier:
            skills.prepare(m, earlier[0], seed)  # the seed's hidden values, as the chain's first step sets them
            _c2_to(m, 0.0, 0.0)
        if len(earlier) > 1:
            _height_to(m, 0.0)
    else:
        for t in earlier:
            p, tr = _prepare(m, t, seed)
            t0 = time.time()
            try:
                out, err = _run_solved(m, t, p), None
            except Exception as ex:
                out, err = {}, repr(ex)
            ok, det = skills.check(m, t, p, tr, out if isinstance(out, dict) else {})
            steps.append({"task": t, "ok": bool(ok) and err is None, "seconds": round(time.time() - t0, 1),
                          "check": det, "error": err})
    params, truth = _prepare(m, task, seed)
    return params, truth, steps


def main():
    skill_file, task, seed, out_file = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 7524
    # --params '{"size": 128}': override the skill's own parameter defaults (used by the factory's tuning).
    # The task's parameters from prepare() always win.
    override = json.loads(sys.argv[sys.argv.index("--params") + 1]) if "--params" in sys.argv else {}
    res = {"task": task, "seed": seed, "ok": False, "seconds": None, "error": None, "stdout": "", "check": {}}
    try:
        m = skills.connect(port)
        params, truth, steps = setup(m, task, seed)
        res["setup_steps"] = steps
        res["setup_failed"] = [s["task"] for s in steps if not s["ok"]]
        res["params"] = params
        res["start_truth"] = _start_truth(m)
        spec = importlib.util.spec_from_file_location("skill_under_test", skill_file)
        mod = importlib.util.module_from_spec(spec)
        buf = io.StringIO()
        # --record DIR: write down every step and picture of the skill (recorder.py) for viewer.py. The skill sees a
        # see-through wrapper; the recorder's own time (saving pictures) is taken off the skill's time.
        record = sys.argv[sys.argv.index("--record") + 1] if "--record" in sys.argv else None
        rec, scope = None, m
        if record:
            from recorder import Recorder, wrap
            rec = Recorder(record)
            scope = wrap(m, rec)
        t0 = time.time()
        out = {}
        try:
            with contextlib.redirect_stdout(buf):
                spec.loader.exec_module(mod)
                out = mod.run(scope, **{**override, **params})
        except Exception:
            res["error"] = traceback.format_exc(limit=8)
        res["seconds"] = round(time.time() - t0 - (rec.overhead if rec else 0.0), 1)
        res["stdout"] = buf.getvalue()[-60000:]   # the whole printout (the factory saves it and shortens it for the LLM)
        res["returned"] = repr(out)[:1500]
        if isinstance(out, dict) and isinstance(out.get("positions_nm"), (list, tuple)):
            try:   # all positions, for the viewer ("returned" above is cut short)
                res["positions_nm"] = [[round(float(x), 1), round(float(y), 1)] for x, y in out["positions_nm"]][:20000]
            except Exception:
                pass
        if rec is not None:
            rec.save({"program": Path(skill_file).name, "task": task, "seed": seed, "params": params,
                      "replay": "--replay" in sys.argv, "stdout": res["stdout"], "error": res["error"],
                      "recorder_overhead_s": round(rec.overhead, 2)})
        ok, det = skills.check(m, task, params, truth, out if isinstance(out, dict) else {})
        res["ok"], res["check"] = bool(ok), det
    except Exception:
        res["error"] = (res["error"] or "") + "\n[bench error]\n" + traceback.format_exc(limit=8)
    Path(out_file).write_text(json.dumps(res, default=float, indent=1))


if __name__ == "__main__":
    main()
