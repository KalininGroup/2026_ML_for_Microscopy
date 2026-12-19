"""Block `evaluator`: runs one skill on some seeds, in a child process (a crashing or hanging skill cannot take the
factory down), and writes a rich report: bench verdict + what the factory may use while learning (ground truth
before/after, AutoScript trace, thumbnails).

Real mode: mlm3.skills.prepare/check on the TEM twin, the skill sees the guard proxy.
Fake mode: a simulated twin (no twin needed) whose success depends on the placeholder skill's `quality`.

    python -m skillfactory.evaluator skill.py tem_autofocus --seeds 1 2 --out runs/x/eval.json [--fake]
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import random
import struct
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

from . import bus, config
from .guard import Recorder, SeedTimeout, wrap
from .metrics import FrameLogger
from .tasks import TASKS


def _frames(logger, task: str, limit: int = 40) -> list[dict]:
    """Compact per-frame view kept in eval.json for the feedback: state, truth and the task's metrics."""
    keys, tk = TASKS[task]["frame_keys"], TASKS[task]["truth_keys"]
    rows = logger.rows if len(logger.rows) <= limit else logger.rows[:4] + logger.rows[-(limit - 4):]
    return [{"frame": r["frame"], "t_s": r["t_s"], "state": r["state"],
             "truth": {k: r["truth"].get(k) for k in tk if k in r["truth"]},
             "m": {k: r["m"][k] for k in keys if k in r["m"]}} for r in rows]


def _png(path: Path, a):
    """Grayscale PNG with numpy + zlib only."""
    import numpy as np
    lo, hi = np.percentile(a, [1, 99.5])
    g = (np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
    raw = b"".join(b"\x00" + row.tobytes() for row in g)
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", g.shape[1], g.shape[0], 8, 0, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _load(path: Path):
    spec = importlib.util.spec_from_file_location("skill_under_test", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _summary(task, seeds, runs, twin_s):
    n = len(runs) or 1
    rate = sum(r["ok"] for r in runs) / n
    mean_t = sum(r["seconds"] for r in runs) / n
    return {"task": task, "seeds": list(seeds), "success_rate": rate, "mean_seconds": mean_t,
            "score": rate / (1 + mean_t / 300.0), "twin_seconds": round(twin_s, 1), "runs": runs}


# ------------------------------------------------------------------ real twin
def _position_diag(skills, task, params, truth, result):
    """Factory-only hint from the ground truth (never available to a delivered skill): where the returned positions
    sit relative to the true particles, so a wrong pixel -> stage mapping shows up as a systematic pattern."""
    if task != "find_particles" or not isinstance(result, dict):
        return None
    import numpy as np
    cx, cy = truth["centre_nm"]
    allp = skills._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    want = [p for p in allp if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
            and params["aspect"][0] <= skills._aspect(p) <= params["aspect"][1]]
    found = np.array([v for v in result.get("positions_nm", []) if len(v) == 2], float).reshape(-1, 2)
    rel = lambda a: [[round(float(x - cx)), round(float(y - cy))] for x, y in a]
    out = {"start_stage_nm": [round(cx), round(cy)], "n_true_all_sizes": len(allp), "n_true_wanted": len(want),
           "n_returned": int(len(found))}
    if want:
        W = np.array([[p["x_nm"], p["y_nm"]] for p in want])
        near = np.argsort(np.hypot(W[:, 0] - cx, W[:, 1] - cy))[:5]
        out["true_wanted_nearest_start_rel_nm"] = [r + [round(want[i]["equivalent_diameter_nm"], 1)]
                                                    for r, i in zip(rel(W[near]), near)]
        out["true_wanted_centroid_rel_nm"] = rel([W.mean(0)])[0]
        out["true_wanted_spread_nm"] = [round(float(v)) for v in W.std(0)]
    if len(found):
        nf = np.argsort(np.hypot(found[:, 0] - cx, found[:, 1] - cy))[:5]
        out["returned_nearest_start_rel_nm"] = rel(found[nf])
        out["returned_centroid_rel_nm"] = rel([found.mean(0)])[0]
        out["returned_spread_nm"] = [round(float(v)) for v in found.std(0)]
    if len(found) and allp:
        T = np.array([[p["x_nm"], p["y_nm"]] for p in allp])
        D = np.hypot(found[:, None, 0] - T[None, :, 0], found[:, None, 1] - T[None, :, 1])
        j = D.argmin(1)
        off = T[j] - found
        tol = np.array([0.5 * allp[k]["equivalent_diameter_nm"] + 5 for k in j])
        out["nearest_true_particle_any_size"] = {
            "median_offset_true_minus_returned_nm": [round(float(v), 1) for v in np.median(off, 0)],
            "median_distance_nm": round(float(np.median(D.min(1))), 1),
            "fraction_within_tolerance": round(float((D.min(1) <= tol).mean()), 3)}
    if len(found) and want:
        out["offset_corrected"] = _f1_offset_corrected(found, want)
    return out


def _f1_bench_rule(found, want):
    """F1 exactly as mlm3.skills.check (greedy, match within 0.5 x d + 5 nm)."""
    import math
    used, tp = set(), 0
    for x, y in found:
        for i, p in enumerate(want):
            if i not in used and math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(found) if len(found) else 0.0
    rec = tp / len(want) if want else 1.0
    return tp, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


def _f1_offset_corrected(found, want, reach_nm=3000.0, bin_nm=10.0):
    """Factory-only: F1 once the twin's hidden stage offset is removed (decision 17 Dec). The offset is the peak of the
    2D histogram of (true - returned) over every pair closer than reach_nm, refined by the median of the pairs within
    2 bins of the peak; the shifted positions are then scored with the bench rule."""
    import numpy as np
    W = np.array([[p["x_nm"], p["y_nm"]] for p in want], float)
    d = (W[None, :, :] - found[:, None, :]).reshape(-1, 2)
    d = d[np.abs(d).max(1) <= reach_nm]
    if not len(d):
        return {"offset_nm": None, "f1": 0.0}
    edges = np.arange(-reach_nm, reach_nm + bin_nm, bin_nm)
    H, ex, ey = np.histogram2d(d[:, 0], d[:, 1], bins=[edges, edges])
    from scipy import ndimage
    H = ndimage.uniform_filter(H, 3)
    i, j = np.unravel_index(int(H.argmax()), H.shape)
    pk = np.array([(ex[i] + ex[i + 1]) / 2, (ey[j] + ey[j + 1]) / 2])
    near = d[np.hypot(*(d - pk).T) <= 2 * bin_nm]
    off = np.median(near, 0) if len(near) else pk
    tp, f1 = _f1_bench_rule(found + off, want)
    tp0, f10 = _f1_bench_rule(found, want)
    return {"offset_nm": [round(float(v), 1) for v in off], "offset_norm_nm": round(float(np.hypot(*off)), 1),
            "pairs_at_peak": int(len(near)), "matched": tp, "f1": round(f1, 4), "f1_raw": round(f10, 4),
            "pass_corrected": bool(f1 >= 0.6)}


CHAIN_TASKS = ("tem_autofocus", "find_particles", "raster_count")   # tasks whose bench start is a misaligned column
# controls the previous task leaves behind on the bench, set before prepare on top of twin.randomize (decision 0014):
# raster_count ends at intensity 0.695, the bench only resets the defocus before tem_autofocus
LEFTOVER = {"tem_autofocus": {"intensity": 0.695}}


START_Z_UM = 45.0     # stage Z drawn per seed in [-45, 45] um before prepare (decision 0017)


def set_start_z(m, seed):
    """Neither the bench's prepare nor twin.randomize moves stage Z: every seed started at the Z the previous seed
    left, so the same seed was a different start from one iteration to the next (seed 1: Z -13, +36, -32, +36 um in
    run bdab). A Z drawn from the seed makes the start reproducible, and still random like a bench chain."""
    from autoscript_tem_microscope_client.structures import StagePosition
    z = float(random.Random("start_z|%s" % seed).uniform(-START_Z_UM, START_Z_UM))
    m.specimen.stage.absolute_move(StagePosition(z=z * 1e-6))
    return z


def evaluate_real(skill_path: Path, task: str, seeds, port: int, out_dir: Path, chain_start: bool = False,
                  seed_cap: float | None = None) -> dict:
    sys.path.insert(0, str(config.MLM3))
    with contextlib.redirect_stdout(io.StringIO()):
        from mlm3 import skills                                # sets up EDMORE
    mod = _load(skill_path)
    m = skills.connect(port)
    runs = []
    for seed in seeds:
        bus.status("evaluator", "busy", "seed %s" % seed)
        bus.emit("evaluator", "twin", "prepare", seed=seed, chain_start=chain_start)
        if chain_start:                                        # the column as the upstream tasks leave it on the bench
            skills._cfg(m).get_value("twin.randomize=%d" % seed)
            if "intensity" in LEFTOVER.get(task, {}):
                m.optics.intensity = LEFTOVER[task]["intensity"]
        start_z_um = set_start_z(m, seed)
        params, truth = skills.prepare(m, task, seed)
        before = skills.metrics(m)
        logger = FrameLogger(task, seed, probe=lambda: skills.metrics(m))
        rec, out = Recorder(frame_hook=logger.on_frame, cap_s=seed_cap), io.StringIO()
        bus.emit("evaluator", "guard", "run_skill", seed=seed)
        t0 = time.time()
        capped = False
        try:
            with contextlib.redirect_stdout(out):
                result, err = mod.run(wrap(m, rec), **params), None
        except SeedTimeout as ex:
            result, err, capped = {}, str(ex), True
        except Exception:
            result, err = {}, traceback.format_exc(limit=6)
        wall = time.time() - t0
        dt = wall - rec.overhead                               # the skill's own time (score), without our metrics
        ok, det = skills.check(m, task, params, truth, result)
        if capped:                                             # too slow counts as a failure, whatever the state
            ok, det = False, dict(det, capped_at_s=seed_cap)
        try:
            diag = _position_diag(skills, task, params, truth, result)
        except Exception as ex:                               # a hint, never a reason to fail the evaluation
            diag = {"error": repr(ex)}
        if diag:
            det = dict(det, position_diagnostic=diag)
        after = skills.metrics(m)
        bus.emit("twin", "evaluator", "check", seed=seed, ok=bool(ok), seconds=round(dt, 1))
        thumbs = []
        for k, im in enumerate(rec.images):
            p = out_dir / ("seed%d_frame%d.png" % (seed, k))
            _png(p, im)
            thumbs.append(str(p))
        runs.append({"seed": seed, "ok": bool(ok), "seconds": round(dt, 1), "params": params, "check": det,
                     "result": result if isinstance(result, dict) else {"returned": repr(result)}, "error": err,
                     "stdout": out.getvalue()[-2000:], "truth_before": before, "truth_after": after,
                     "trace": rec.summary(), "thumbnails": thumbs, "seconds_wall": round(wall, 1),
                     "factory_overhead_s": round(rec.overhead, 2), "n_frames": rec.n_frames,
                     "frames": _frames(logger, task), "chain_start": chain_start, "start_z_um": round(start_z_um, 3)})
    return _summary(task, seeds, runs, sum(r["seconds_wall"] for r in runs))


# ------------------------------------------------------------------ fake twin
FAKE_CALLS = ["m.optics.magnification.value", "m.acquisition.acquire_camera_image", "m.optics.focusing.tem.defocus",
              "m.specimen.stage.absolute_move", "m.acquisition.acquire_camera_image"]


def evaluate_fake(skill_path: Path, task: str, seeds, out_dir: Path) -> dict:
    mod = _load(skill_path)
    q = float(getattr(mod, "SKILL", {}).get("parameters", {}).get("quality", 0.3))
    runs = []
    for seed in seeds:
        rng = random.Random("%s|%s|%.2f" % (task, seed, q))
        bus.status("evaluator", "busy", "seed %s (fake twin)" % seed)
        bus.emit("evaluator", "twin", "prepare", seed=seed)
        time.sleep(0.3)
        import numpy as np
        nrng = np.random.default_rng(rng.randrange(1 << 30))
        df = [nrng.uniform(-3000, 3000)]
        logger = FrameLogger(task, seed, probe=lambda: {"defocus_nm": df[0], "fake": True})
        rec = Recorder(frame_hook=logger.on_frame)
        bus.emit("evaluator", "guard", "run_skill", seed=seed)
        t0 = time.time()
        err = None
        try:
            mod.run(None)
        except Exception:
            err = traceback.format_exc(limit=3)
        for k in range(rng.randint(4, 9)):
            time.sleep(rng.uniform(0.08, 0.25))
            path = FAKE_CALLS[k % len(FAKE_CALLS)]
            rec.add("set" if path.endswith(("value", "defocus")) else "call", path, "", 0.1)
            if "acquire" in path:                                # a synthetic frame: noise + a soft beam disc
                df[0] *= nrng.uniform(0.2, 0.9)
                y, x = np.mgrid[:256, :256]
                beam_ = 3000 * (np.hypot(y - 128 - nrng.normal(0, 20), x - 128 - nrng.normal(0, 20)) < 110)
                rec.image(beam_ + nrng.normal(400, 30 + abs(df[0]) / 50, (256, 256)), 0.5)
        sim_s = rng.uniform(8, 40) * (1.4 - q)                 # simulated twin seconds
        ok = err is None and rng.random() < q
        bus.emit("twin", "evaluator", "check", seed=seed, ok=ok, seconds=round(sim_s, 1))
        efrac = rng.uniform(0.2, 0.95) if ok else rng.uniform(1.1, 4.0)
        runs.append({"seed": seed, "ok": ok, "seconds": round(sim_s, 1), "params": {},
                     "check": {"fake": True, "error_frac": round(efrac, 2)},
                     "result": {}, "error": err, "stdout": "", "truth_before": {}, "truth_after": {},
                     "trace": rec.summary(), "thumbnails": [], "n_frames": rec.n_frames,
                     "frames": _frames(logger, task)})
        time.sleep(0.2)
    return _summary(task, seeds, runs, sum(r["seconds"] for r in runs))


# ------------------------------------------------------------------ parent side
def evaluate(skill_path: Path, task: str, seeds, out_dir: Path, cfg, stage: str) -> dict:
    """Runs the child process, returns its report (or a fatal one) and journals the twin time."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "eval.json"
    cmd = [sys.executable, "-W", "ignore", "-m", "skillfactory.evaluator", str(skill_path), task,
           "--seeds", *map(str, seeds), "--port", str(cfg.port), "--out", str(out)] + (["--fake"] if cfg.fake else []) \
        + (["--chain-start"] if getattr(cfg, "chain_start", False) and task in CHAIN_TASKS and stage != "bench" else []) \
        + (["--seed-cap", str(cfg.budget.seed_cap_s)] if getattr(cfg.budget, "seed_cap_s", None) and stage != "bench" else [])
    bus.status("evaluator", "busy", "%s seeds %s" % (stage, list(seeds)))
    t0 = time.time()
    with bus.context(stage=stage):
        env = bus.child_env()
    try:
        p = subprocess.run(cmd, cwd=str(config.ROOT), capture_output=True, text=True, env=env,
                           timeout=cfg.budget.per_seed_timeout_s * len(seeds) + 60)
        ev = json.loads(out.read_text()) if p.returncode == 0 and out.exists() else {
            "fatal": "evaluator crashed (rc=%d): %s" % (p.returncode, (p.stderr or "")[-3000:])}
    except subprocess.TimeoutExpired:
        ev = {"fatal": "timeout: longer than %.0f s per seed" % cfg.budget.per_seed_timeout_s}
    if "fatal" in ev:
        ev.update(task=task, seeds=list(seeds), success_rate=0.0, mean_seconds=0.0, score=0.0, runs=[],
                  twin_seconds=round(time.time() - t0, 1))
    n_frames = sum(r.get("n_frames", 0) for r in ev.get("runs", []))
    if n_frames:
        bus.emit("metrics", "feedback", "metrics", frames=n_frames)
    bus.emit("evaluator", "feedback", "report", stage=stage, seeds=list(seeds), success_rate=ev["success_rate"],
             mean_seconds=round(ev["mean_seconds"], 1), score=round(ev["score"], 3), twin_seconds=ev["twin_seconds"],
             fatal=ev.get("fatal"))
    bus.status("evaluator", "ok" if ev["success_rate"] > 0 else "fail",
               "%s %.0f%%" % (stage, 100 * ev["success_rate"]))
    return ev


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("skill")
    ap.add_argument("task")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--port", type=int, default=7524)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--chain-start", action="store_true", help="twin.randomize=<seed> before prepare (decision 0012)")
    ap.add_argument("--seed-cap", type=float, help="stop a seed after this many seconds of skill time (failure)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    r = (evaluate_fake(Path(a.skill), a.task, a.seeds, out.parent) if a.fake
         else evaluate_real(Path(a.skill), a.task, a.seeds, a.port, out.parent, a.chain_start, a.seed_cap))
    out.write_text(json.dumps(r, indent=1, default=float))


if __name__ == "__main__":
    main()
