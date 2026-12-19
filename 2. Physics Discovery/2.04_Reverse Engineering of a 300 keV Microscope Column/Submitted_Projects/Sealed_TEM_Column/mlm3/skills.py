"""
Challenge 3.13, AI skill factory: an LLM writes microscope skills, and they then run without any LLM. This module is
the bench that runs and scores those skills on EDMORE's TEM twin (AutoScript, port 7524).

A skill is one Python file in a skills folder:

    SKILL = {"name": "tem_autofocus", "instrument": "TEM", "task": "tem_autofocus",
             "description": "...", "parameters": {...}}
    def run(microscope, **params) -> dict: ...

``microscope`` is a connected ``TemMicroscopeClient``. Inside ``run`` a skill uses only vendor AutoScript calls and
plain Python (numpy, scipy, scikit-image): no LLM, no network, no twin-only ``twin.*`` calls. The factory, the
participants' tool, may use an LLM as much as it likes to write, test and repair skills against this bench.

Tasks. ``prepare`` gives the twin a random, seeded state; ``check`` scores the skill with the twin's ground truth:

| task | the skill gets | the skill must | success |
|---|---|---|---|
| tem_autofocus | defocus of 0.5-3 µm either way (readback 0 at the start), 200 kx, Au on holey carbon | bring the objective to focus | abs(defocus) < 50 nm |
| eucentric_height | hidden eucentric-height error of 5-15 µm, either sign | set stage Z to the eucentric height | abs(error) < 0.5 µm |
| center_c2_aperture | C2 aperture off centre | centre it (TEM, beam spread and converged) | misalignment metric < 0.01 |
| find_particles | params: size_nm [min, max], aspect [min, max]; MgO/Au/ZnO powder | return {"positions_nm": [[x, y], ...]} of matching particles within 3 µm of the start | F1 >= 0.6 (match within 0.5 × size) |
| raster_count | params: region_nm [x0, y0, x1, y1] (about 2 × 2 µm); Au on holey carbon | tile the region with images, stitch, count the particles | abs(count error) <= 15 % |

STEM autofocus is planned for the next twin release; its check needs the probe-focus truth over the STEM API.

Start state: `prepare(m, task, seed)` gives the same start for a seed whatever ran before: stage at the seeded x, y
with z = 0 and no tilt, the hidden stage-calibration offset cleared, beam controls (intensity, spot size, beam and
image shift, beam tilt) at the twin's defaults, the seed's column misalignment at the level "slight" (the eucentric-
height and C2-aperture tasks with their own larger errors), and the objective focused on the eucentric plane. The
defocus readback (`optics.focusing.tem.defocus`) reads 0 at the start of every task: as on a real microscope its zero
is arbitrary, so it tells nothing about where true focus is; use it for relative steps only.

Positions and regions are in the frame a skill can observe: the stage readout plus the position in the image. The
stage readout is not exact (hidden stage calibration error, magnification-dependent image offset, as on the real
instrument), so the check measures the offset of the true start view from the readout at the end of `prepare` and
grades `positions_nm` and `region_nm` in that frame. Moving the stage adds calibration error, so register your images
rather than trusting the readout.

Score of a skill: success rate over the seeds ÷ (1 + mean time / 300 s). Generalisation is tested on seeds and, for
find_particles and raster_count, specimens the factory has not seen. The challenge score is the mean over the tasks;
a missing skill scores 0.

    python -m mlm3.skills skills/ --seeds 5 [--tasks tem_autofocus eucentric_height]
"""
from __future__ import annotations

import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np

from . import edmore

edmore.setup()
from tem_twin3 import multiscale as ms  # noqa: E402

TASKS = ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"]


def connect(port=7524):
    import contextlib
    import io
    from autoscript_tem_microscope_client import TemMicroscopeClient
    m = TemMicroscopeClient()
    with contextlib.redirect_stdout(io.StringIO()):
        m.connect("127.0.0.1", port)
    return m


def _cfg(m):
    return m.service.autoscript.server.configuration


def metrics(m):
    return json.loads(_cfg(m).get_value("twin.metrics"))


DEFAULT_CONTROLS = {"intensity": 0.457138, "spot_size_index": 3}         # the twin's start-up values
START_LEVEL = {"tem_autofocus": {}, "eucentric_height": {"z0": 0.33}, "center_c2_aperture": {"ap": 1.0, "cax": 0.0},
               "find_particles": {}, "raster_count": {}}


_CALSTAGE_WARNED = []


def _check_calstage(reply):
    """An EDMORE TEM twin without the calStage reset (EDMORE PR #12) ignores it: the stage-calibration offset built up
    by earlier moves stays, so a seed's regions depend on what ran before. Warn once."""
    try:
        ok = "calStage" in json.loads(reply)
    except (TypeError, ValueError):
        ok = False
    if not ok and not _CALSTAGE_WARNED:
        _CALSTAGE_WARNED.append(True)
        import warnings
        warnings.warn("this TEM twin ignores the stage-calibration reset (EDMORE without PR #12): a seed's start "
                      "depends on what ran before. Update EDMORE, or restart the twin before each task.", stacklevel=3)


def _reset_column(m, seed, level_params):
    """The same start for a seed whatever ran before: beam controls back to the twin's defaults, the seed's column
    (twin.randomize: its hidden misalignment, drift and hysteresis), then the misalignment level "slight" (errors a
    fixed fraction of the seed's draw, measured from the controls as they now stand) with the task's own errors
    (eucentric height: 1/3 of the draw, 5-15 um; C2 aperture: the full draw, with the beam on the C2 lens axis
    (cax 0), as the lens offset moves the beam with the intensity exactly as the aperture offset does and no image
    separates the two); the objective focused on the
    eucentric plane, the defocus readback 0 there."""
    from autoscript_tem_microscope_client.structures import Point
    o = m.optics
    o.intensity = DEFAULT_CONTROLS["intensity"]
    o.spot_size_index = DEFAULT_CONTROLS["spot_size_index"]
    for k in ("beam_shift", "beam_tilt", "image_shift"):
        setattr(o.deflectors, k, Point(0.0, 0.0))
    cfg = _cfg(m)
    cfg.get_value("twin.randomize=%d" % seed)
    cfg.get_value("twin.state=" + json.dumps({"level": "slight", "mis": level_params}))
    f, mt = o.focusing.tem, metrics(m)                  # objective focused on the eucentric plane, readback 0 there
    f.defocus = f.defocus + (mt["eucentricZ_um"] * 1e3 - mt["defocus_nm"]) * 1e-9
    f.reset_defocus()


def _base(m, sample, seed, mag=None, task=None):
    from autoscript_tem_microscope_client.structures import StagePosition
    cfg = _cfg(m)
    cfg.get_value("twin.holder=in")
    t0 = time.time()
    while m.vacuum.state != "Ready" and time.time() - t0 < 180:
        time.sleep(2)
    cfg.get_value("twin.msample=" + sample)
    m.vacuum.column_valves.open(); m.optics.unblank()
    rng = np.random.default_rng(seed)
    m.specimen.stage.absolute_move(StagePosition(x=rng.uniform(-2e-6, 2e-6), y=rng.uniform(-2e-6, 2e-6), z=0.0,
                                                 a=0.0, b=0.0))
    reply = cfg.get_value("twin.state=" + json.dumps({"calStage": {"x": 0.0, "y": 0.0}}))   # no stage error from
    _check_calstage(reply)                                                                   # earlier moves
    if mag:
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / mag)))
    _reset_column(m, seed, START_LEVEL.get(task, {}))
    return rng


def _frame_offset(m):
    """Offset (nm) of the true image centre from the stage readout, at the start of a task. The twin, like the
    real instrument, has a hidden stage-calibration error and a magnification-dependent image offset, so the stage
    readout is not where the image is. A skill can only work in the frame it sees (stage readout + position in the
    image), so the check converts the ground truth into that frame with this offset."""
    from autoscript_tem_microscope_client.enumerations import CameraType
    m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.05)
    cx, cy = json.loads(_cfg(m).get_value("twin.mtruth"))["last"]["centre_nm"]
    p = m.specimen.stage.position
    return float(cx) - p.x * 1e9, float(cy) - p.y * 1e9


def prepare(m, task, seed):
    """Random, seeded start for a task; returns (params for the skill, private truth for the check)."""
    if task == "tem_autofocus":
        rng = _base(m, "Au_on_holey_carbon", seed, 200_000, task)
        f = m.optics.focusing.tem
        f.defocus = 0.0
        df0 = metrics(m)["defocus_nm"]
        f.defocus = (-df0 + rng.uniform(500, 3000) * rng.choice([-1, 1])) * 1e-9
        f.reset_defocus()              # the readback reads 0 at the start: its zero says nothing about true focus
        return {}, {}
    if task == "eucentric_height":
        _base(m, "Au_on_holey_carbon", seed, 100_000, task)
        return {}, {"start_um": metrics(m)["eucentricZ_um"]}
    if task == "center_c2_aperture":
        _base(m, "Au_on_holey_carbon", seed, 20_000, task)
        return {}, {"start": metrics(m)["c2Aperture"]}
    if task == "find_particles":
        rng = _base(m, "MgO_Au_ZnO_powder", seed, 20_000, task)
        lo = float(rng.choice([10, 20, 40])); size = [lo, lo * 3]
        aspect = [1.0, 1.6] if rng.uniform() < 0.5 else [3.0, 50.0]
        p = m.specimen.stage.position
        return {"size_nm": size, "aspect": aspect}, {"centre_nm": (p.x * 1e9, p.y * 1e9), "offset_nm": _frame_offset(m)}
    if task == "raster_count":
        rng = _base(m, "Au_on_holey_carbon", seed, 20_000, task)
        x0, y0 = rng.uniform(-3000, 1000, 2)
        return {"region_nm": [x0, y0, x0 + 2000.0, y0 + 2000.0]}, {"offset_nm": _frame_offset(m)}
    raise KeyError(task)


def _particles(sample, x0, y0, x1, y1):
    return ms.build(sample).truth(x0, y0, x1, y1).get("particles") or []


def _aspect(p):
    s = p["size_nm"]
    if "L" in s:
        return s["L"] / max(s.get("d", 1.0), 1e-6)
    return 1.0


def check(m, task, params, truth, result):
    """(success, details) with the twin's ground truth."""
    if task == "tem_autofocus":
        d = metrics(m)["defocus_nm"]
        return abs(d) < 50, {"defocus_nm": d}
    if task == "eucentric_height":
        e = metrics(m)["eucentricZ_um"]
        return abs(e) < 0.5, {"start_um": truth["start_um"], "end_um": e}
    if task == "center_c2_aperture":
        e = metrics(m)["c2Aperture"]
        return e < 0.01, {"start": truth["start"], "end": e}
    if task == "find_particles":
        ox, oy = truth.get("offset_nm", (0.0, 0.0))             # positions are graded in the skill's frame
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy                               # the true centre of the start view
        ps = [p for p in _particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
              if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
              and params["aspect"][0] <= _aspect(p) <= params["aspect"][1]]
        found = [(float(v[0]) + ox, float(v[1]) + oy) for v in (result or {}).get("positions_nm", [])]
        used, tp = set(), 0
        for x, y in found:
            for i, p in enumerate(ps):
                if i not in used and math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                    used.add(i); tp += 1
                    break
        prec = tp / len(found) if found else 0.0
        rec = tp / len(ps) if ps else 1.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return f1 >= 0.6, {"true": len(ps), "found": len(found), "matched": tp, "f1": f1}
    if task == "raster_count":
        ox, oy = truth.get("offset_nm", (0.0, 0.0))             # the region is given in the skill's frame
        x0, y0, x1, y1 = params["region_nm"]
        n_true = len(_particles("Au_on_holey_carbon", x0 + ox, y0 + oy, x1 + ox, y1 + oy))
        n = int((result or {}).get("count", -1))
        err = abs(n - n_true) / max(n_true, 1)
        return err <= 0.15, {"true": n_true, "count": n, "relative_error": err}
    raise KeyError(task)


def load_skills(folder):
    out = {}
    for f in sorted(Path(folder).glob("*.py")):
        spec = importlib.util.spec_from_file_location("skill_" + f.stem, str(f))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        meta = getattr(mod, "SKILL", None)
        if meta and hasattr(mod, "run"):
            out[meta.get("task", meta.get("name"))] = mod
    return out


def evaluate(folder, seeds=(1, 2, 3), tasks=None, port=7524, log=print):
    m = connect(port)
    skills = load_skills(folder)
    res = {}
    for task in tasks or TASKS:
        mod = skills.get(task)
        if mod is None:
            res[task] = {"score": 0.0, "note": "no skill"}
            log("%-20s no skill" % task)
            continue
        runs = []
        for seed in seeds:
            params, truth = prepare(m, task, seed)
            t0 = time.time()
            try:
                out, err = mod.run(m, **params), None
            except Exception as ex:
                out, err = {}, repr(ex)
            dt = time.time() - t0
            ok, det = check(m, task, params, truth, out)
            runs.append(dict(seed=seed, ok=bool(ok), seconds=round(dt, 1), error=err, **det))
            log("%-20s seed %d  %s  %.1f s  %s" % (task, seed, "ok  " if ok else "FAIL", dt, json.dumps(det, default=float)))
        rate = float(np.mean([r["ok"] for r in runs]))
        mean_t = float(np.mean([r["seconds"] for r in runs]))
        res[task] = {"score": rate / (1 + mean_t / 300.0), "success_rate": rate, "mean_seconds": mean_t, "runs": runs}
    total = float(np.mean([res.get(t, {"score": 0.0})["score"] for t in TASKS]))
    return {"score": total, "tasks": res}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Score a folder of generated skills (challenge 3.13) on the TEM twin.")
    ap.add_argument("folder")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--tasks", nargs="*", choices=TASKS)
    ap.add_argument("--port", type=int, default=7524)
    a = ap.parse_args(argv)
    r = evaluate(a.folder, range(a.first_seed, a.first_seed + a.seeds), a.tasks, a.port)
    print("\nscore %.3f" % r["score"])
    Path(a.folder, "result.json").write_text(json.dumps(r, indent=1, default=float))


if __name__ == "__main__":
    main()
