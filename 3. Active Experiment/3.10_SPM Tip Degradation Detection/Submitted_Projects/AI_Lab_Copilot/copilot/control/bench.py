"""Scan time against image error: constant speed, Nguyen's rule, our planner, and a planner that sees the truth.

    conda run -n microhack python -m copilot.control.bench --quick           # < 2 min, table only
    conda run -n microhack python -m copilot.control.bench                   # full set, writes results/track_b/
    conda run -n microhack python -m copilot.control.bench --out DIR --seeds 40 --budget-hours 6 [--workers 8]
    conda run -n microhack python -m copilot.control.bench --tune            # what the fixed settings come from

One case = one sample (class, seed) at one gain setting, scanned by every method at several operating points.

- Image error: rms over the image of recorded height minus the pixel mean of `ideal` (what a perfect loop records),
  after removing each line's mean offset, trace and retrace pooled. Also on the edge mask, the 99th percentile of
  |error|, and the peak deflection. "centre" repeats the comparison against `ideal` at the pixel centre, which
  holds a part no speed can remove. `err_est`: track Q's truth-free `within_error_nm`, for information.
- Time: the simulator's clock, including both turnarounds of every line and the planner's first lines.
- "Time saved at equal error": for a reference error E (the error of constant speed at `REF_RATES`), the scan time of
  the fastest constant speed that reaches E, against the fastest operating point of the method that reaches E,
  both interpolated in log time / log error. A class median is over seeds; the spread is the quartiles and the
  extremes. A method that cannot reach E within its operating points gives no number; `n` counts the others.
- Seeds: settings were chosen on `TUNE_SEED0` + 0, 1, ...; reported numbers use `TEST_SEED0` * (class number) + 0, 1, ...
- Gains: "default" = the sample's preset; "tuned" = integral gain chosen for the lowest constant-speed error
  (`--tune`). On microstructures that error keeps falling up to the stability limit (12566 1/s at these piezo
  settings), so "tuned" is 11000, 88 % of it; on silicon the error has its minimum at 5600.

With --out DIR: `cases.jsonl` (one row per finished case, flushed), `bench.log`, and at the end `summary.csv`,
`table.txt` and `speed_vs_error.png`. A restart skips finished cases; rows written by other code or settings (the
signature) are ignored. Results do not depend on the order, the interruptions or the number of workers.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from copilot.contracts import NOMINAL_TIP
from copilot.control import speed as sp
from copilot.quality.score import quality_score
from copilot.samples.microstructure import KINDS, edge_mask, microstructure_params, microstructure_surface
from copilot.samples.silicon import (SILICON_LOOP, SILICON_NOISE, SILICON_SCAN_CORR_NM, SILICON_SCAN_SQ_NM, SILICON_TIP,
                                     silicon_surface)
from copilot.sim.afm_sim import LoopParams, NoiseParams, pixel_mean
from copilot.sim.dilate import dilate_tips
from copilot.sim.world import SimWorld

ROOT = Path(__file__).resolve().parents[2]
PIXEL_NM = 2.0
CLASSES = KINDS + ("silicon",)
GAINS = ("default", "tuned")
KI = {"default": {"micro": LoopParams().Ki, "silicon": SILICON_LOOP.Ki}, "tuned": {"micro": 11000.0, "silicon": 5600.0}}
TUNE_SEED0, TEST_SEED0 = 100, 20000
CONST_RATES = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0, 16.0, 22.0, 30.0, 39.0)
REF_RATES = (4.0, 8.0, 16.0)
PLAN_RATES = (2.0, 3.0, 4.5, 7.0, 10.0, 15.0, 21.0, 28.0, 36.0)   # targets: the constant-speed error at these rates
FIXED_RATES = (1.5, 2.5, 4.0, 6.5, 10.0, 16.0, 25.0, 38.0)
SCALES = (0.17, 0.3, 0.55, 1.0, 1.8, 3.2)                 # Nguyen's rule; 1 = as published
PRICES = (0.02, 0.07, 0.25, 0.8, 2.5, 8.0, 30.0, 100.0)
NGUYEN_TUNED_NM = 0.6                                     # best of --tune over both gain settings
METHODS = {"planner": "planner", "fixed": "planner, fixed line time", "nguyen": "Nguyen rule, 3.5 nm",
           "nguyen_t": "Nguyen rule, tuned threshold", "preview": "planner shown the next line", "oracle": "oracle (true line)"}
POINT = ("time_s", "err", "err_edge", "p99", "peak", "peak_med", "err_centre", "err_est")


# ----------------------------------------------------------------------------------------------------------
# one scan, one case
# ----------------------------------------------------------------------------------------------------------
class Oracle(sp.SpeedPlanner):
    """The planner's allocation on the true contact line about to be scanned, with the true gain, more iterations
    and no widening. The bound for a planner of this kind; not a strict bound (it plans with the loop model).
    With widen_px as in the planner ("preview") the gap to the planner is the price of seeing only line k - 1."""

    def __init__(self, ideal, ki, price, **kw):
        super().__init__(price=price, **kw)
        self.ideal, self.true_ki = ideal, ki

    def plan(self, line, last):
        self.dwell = sp.allocate(self.ideal[line], self.true_ki, sp._setpoint(last, self.header), self.dwell,
                                 self.fixed_price, 0.0, self.lo, self.hi, self.ratio, self.n_iter, self.floor,
                                 self.widen[0])
        return sp._action(line, self.dwell)


def make_sample(cls: str, seed: int, gain: str, shape, ki: float | None = None) -> dict:
    if cls == "silicon":
        s = silicon_surface(shape, PIXEL_NM, seed, sq_nm=SILICON_SCAN_SQ_NM, corr_nm=SILICON_SCAN_CORR_NM)
        tip, noise, mask, group = SILICON_TIP, SILICON_NOISE, None, "silicon"
    else:
        s = microstructure_surface(shape, PIXEL_NM, seed, cls)
        p = microstructure_params(seed, cls, PIXEL_NM)
        mask = edge_mask(microstructure_surface(shape, PIXEL_NM, seed, cls, roughness_nm=0.0), PIXEL_NM,
                         halo_nm=max(p["sidewall_run_nm"], 2 * PIXEL_NM))
        tip, noise, group = NOMINAL_TIP, NoiseParams(), "micro"
    ideal = np.asarray(dilate_tips(s, tip, PIXEL_NM), dtype=np.float64)
    ki = KI[gain][group] if ki is None else ki
    return {"ideal": ideal, "mask": mask, "noise": noise, "loop": LoopParams(Ki=ki), "ki": ki, "seed": seed,
            "angle_deg": None if cls == "silicon" else p["angle_deg"]}


def run_scan(smp: dict, ctl, keep: bool = False):
    """One image under controller `ctl`. Returns the numbers named in POINT (and the raw rows if `keep`)."""
    w = SimWorld(smp["ideal"], pixel_size_nm=PIXEL_NM, line_rate_hz=1.0, loop=smp["loop"], noise=smp["noise"],
                 scan_seed=smp["seed"])
    ctl.reset(w.header)
    ny, nx = smp["ideal"].shape
    h, err = np.empty((2, ny, nx)), np.empty((2, ny, nx))
    t, peak, last, acts = 0.0, np.empty(ny), None, []
    for k in range(ny):
        act = ctl.plan(k, last)
        last = w.step(act)
        h[0, k], h[1, k] = last.height_trace, last.height_retrace
        err[0, k], err[1, k] = last.error_trace, last.error_retrace
        t += last.line_duration_s
        peak[k] = last.diag["peak_deflection_nm"]
        if keep:
            acts.append((act, last))
    e = h - pixel_mean(smp["ideal"])
    e -= e.mean(axis=2, keepdims=True)
    e_centre = h - smp["ideal"]
    e_centre -= e_centre.mean(axis=2, keepdims=True)
    rms = lambda a: float(np.sqrt(np.mean(a * a)))
    mask = smp["mask"]
    est = float(quality_score(h[0], h[1], err[0], err[1], pixel_size_nm=PIXEL_NM)["within_error_nm"])
    out = [t, rms(e), rms(e[:, mask]) if mask is not None else math.nan, float(np.percentile(np.abs(e), 99)),
           float(peak.max()), float(np.median(peak)), rms(e_centre), est]
    return (out, e, acts) if keep else out


def price_unit(smp: dict) -> float:
    """Price (nm^2/s) at which 8 Hz is about right on average, to place the oracle's operating points."""
    n = smp["ideal"].shape[1]
    d = np.full((2, n), 0.5 / 8.0 / n)
    rows = smp["ideal"][::8]
    return max(float(np.mean([sp.time_value(r, d, smp["ki"], 5.0)[0].clip(0).mean() for r in rows])), 1e-6) / d[0, 0]


def run_case(key, shape) -> dict:
    cls, seed, gain = key
    t0 = time.perf_counter()
    smp = make_sample(cls, seed, gain, shape)
    pts = {"const": [run_scan(smp, sp.ConstantSpeed(r)) for r in CONST_RATES]}
    ce = [p[1] for p in pts["const"]]
    pts["planner"] = [run_scan(smp, sp.SpeedPlanner(target_error_nm=float(np.interp(r, CONST_RATES, ce))))
                      for r in PLAN_RATES]
    pts["fixed"] = [run_scan(smp, sp.SpeedPlanner(line_rate_hz=r)) for r in FIXED_RATES]
    pts["nguyen"] = [run_scan(smp, sp.NguyenRule(s)) for s in SCALES]
    pts["nguyen_t"] = [run_scan(smp, sp.NguyenRule(s, threshold_nm=NGUYEN_TUNED_NM)) for s in SCALES]
    u = price_unit(smp)
    pts["oracle"] = [run_scan(smp, Oracle(smp["ideal"], smp["ki"], u * q, widen_px=0, n_iter=60,
                                           value_floor=1e-9)) for q in PRICES]
    pts["preview"] = [run_scan(smp, Oracle(smp["ideal"], smp["ki"], u * q)) for q in PRICES]
    return {"cls": cls, "seed": seed, "gain": gain, "angle_deg": smp["angle_deg"], "points": pts,
            "wall_s": time.perf_counter() - t0}


# ----------------------------------------------------------------------------------------------------------
# comparison at equal error
# ----------------------------------------------------------------------------------------------------------
def time_at(points, err: float, column: int = 0, by: int = 1) -> float:
    """Least time (or the value of another column at that operating point) at which the method's curve reaches
    `err` (POINT column `by`); log-log interpolation between neighbouring operating points. NaN if it never does."""
    p = np.array(points, dtype=float)
    p = p[np.argsort(p[:, 0])]
    best, val = math.inf, math.nan
    for i in range(len(p)):
        if p[i, by] <= err and p[i, 0] < best:
            best, val = p[i, 0], p[i, column]
        if i + 1 < len(p) and (p[i, by] - err) * (p[i + 1, by] - err) < 0:
            f = math.log(err / p[i, by]) / math.log(p[i + 1, by] / p[i, by])
            t = p[i, 0] * (p[i + 1, 0] / p[i, 0]) ** f
            if t < best:
                best, val = t, p[i, column] * (p[i + 1, column] / p[i, column]) ** f
    return float(val)


def summarise(rows) -> list[dict]:
    """One record per gain, class, reference rate and method, over the seeds in `rows`. Order-independent."""
    out = []
    rows = sorted(rows, key=lambda r: (r["cls"], r["seed"]))
    for gain in GAINS:
        for cls in CLASSES:
            sel = [r for r in rows if r["gain"] == gain and r["cls"] == cls]
            for ref in REF_RATES if sel else ():
                for m in METHODS:
                    save, d_edge, d_p99, d_peak, errs, centre, est = [], [], [], [], [], [], []
                    for r in sel:
                        c, q = r["points"]["const"], r["points"][m]
                        e = float(np.interp(ref, CONST_RATES, [p[1] for p in c]))
                        tc, tq = time_at(c, e), time_at(q, e)
                        errs.append(e)
                        ec = float(np.interp(ref, CONST_RATES, [p[6] for p in c]))
                        t2 = time_at(q, ec, by=6)
                        if math.isfinite(t2):
                            centre.append(100 * (1 - t2 / time_at(c, ec, by=6)))
                        if not math.isfinite(tq):
                            continue
                        save.append(100 * (1 - tq / tc))
                        est.append(time_at(q, e, 7) / e)
                        for col, lst in ((2, d_edge), (3, d_p99), (5, d_peak)):
                            if cls != "silicon" or col != 2:
                                lst.append(100 * (time_at(q, e, col) / time_at(c, e, col) - 1))
                    med = lambda a: float(np.median(a)) if a else math.nan
                    q = np.percentile(save, [0, 25, 50, 75, 100]) if save else [math.nan] * 5
                    out.append({"gain": gain, "class": cls, "ref_rate_hz": ref, "method": m, "n": len(save),
                                "n_seeds": len(sel), "ref_error_nm": med(errs), "saved_min": float(q[0]),
                                "saved_q25": float(q[1]), "saved_median": float(q[2]), "saved_q75": float(q[3]),
                                "saved_max": float(q[4]), "saved_median_centre": med(centre), "n_centre": len(centre),
                                "estimated_over_true_error": med(est), "edge_error_change": med(d_edge), "p99_change": med(d_p99),
                                "peak_deflection_change": med(d_peak)})
    return out


def table(summary) -> str:
    """Time saved in % at equal image error: median [quartiles] over seeds, at each reference rate."""
    lines = []
    for gain in GAINS:
        for ref in REF_RATES:
            part = [s for s in summary if s["gain"] == gain and s["ref_rate_hz"] == ref]
            if not part:
                continue
            ki = KI[gain]
            lines.append(f"\n{gain} gains (Ki {ki['micro']:.0f}, silicon {ki['silicon']:.0f} 1/s), at the error of constant "
                         f"speed at {ref:g} Hz. Time saved in %, median [quartiles] (worst seed); n if not all seeds")
            lines.append(f"{'class':<10}{'seeds':>5}{'err nm':>8}  " + "".join(f"{m:<25}" for m in METHODS))
            for cls in CLASSES:
                rec = {s["method"]: s for s in part if s["class"] == cls}
                if not rec:
                    continue
                cells = []
                for m in METHODS:
                    s = rec[m]
                    cell = "not reached" if not s["n"] else (
                        f"{s['saved_median']:.0f} [{s['saved_q25']:.0f}, {s['saved_q75']:.0f}] ({s['saved_min']:.0f})"
                        + (f" n{s['n']}" if s["n"] < s["n_seeds"] else ""))
                    cells.append(f"{cell:<25}")
                lines.append(f"{cls:<10}{rec['planner']['n_seeds']:>5}{rec['planner']['ref_error_nm']:>8.2f}  " + "".join(cells))
    lines.append("\nmethods: " + "; ".join(f"{k} = {v}" for k, v in METHODS.items()))
    lines.append("planner, median time saved with the pixel-mean reference (primary) | pixel-centre reference, at "
                 + "/".join(f"{x:g}" for x in REF_RATES) + " Hz: " + "; ".join(
                     f"{g} {c} " + "/".join(f"{s['saved_median']:.0f}" for s in sel) + " | "
                     + "/".join(f"{s['saved_median_centre']:.0f}" for s in sel)
                     for g in GAINS for c in CLASSES
                     for sel in [[s for s in summary if (s["gain"], s["class"], s["method"]) == (g, c, "planner")]] if sel))
    side = [s for s in summary if s["method"] == "planner" and s["ref_rate_hz"] == 8.0]
    lines.append("planner at equal image error (8 Hz reference), median change against constant speed: " + "; ".join(
        f"{s['gain']} {s['class']} edge error {s['edge_error_change']:+.0f} %, p99 {s['p99_change']:+.0f} %, peak deflection "
        f"per line {s['peak_deflection_change']:+.0f} %, truth-free estimate / true error "
        f"{s['estimated_over_true_error']:.2f}" for s in side))
    return "\n".join(lines)


def figure(rows, path: Path) -> None:
    """Curves: median over seeds of time and error, each normalised per seed to constant speed at 8 Hz."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"const": ("constant speed", "#444444", "o-"), "nguyen": ("Nguyen rule, as published", "#c9a227", "v:"),
             "nguyen_t": ("Nguyen rule, threshold tuned", "#d95f02", "^-"), "planner": ("our planner", "#1f6fb4", "s-"),
             "oracle": ("oracle (sees the true line)", "#7a7a7a", "--")}
    e_grid = np.geomspace(0.15, 4.0, 40)
    fig, axes = plt.subplots(2, len(CLASSES), figsize=(2.6 * len(CLASSES), 6.4), sharex=True, sharey=True,
                             layout="constrained")
    for i, gain in enumerate(GAINS):
        for j, cls in enumerate(CLASSES):
            ax = axes[i, j]
            sel = sorted((r for r in rows if r["gain"] == gain and r["cls"] == cls), key=lambda r: r["seed"])
            for m, (_, color, fmt) in style.items():
                curves = []
                for r in sel:
                    k = CONST_RATES.index(8.0)
                    t8, e8 = r["points"]["const"][k][:2]
                    lo = min(p[1] for p in r["points"][m])
                    hi = max(p[1] for p in r["points"][m])
                    curves.append([time_at(r["points"][m], e * e8) / t8 if lo <= e * e8 <= hi else math.nan
                                   for e in e_grid])
                if not curves:
                    continue
                c = np.array(curves)
                ok = np.isfinite(c).all(axis=0)                # only where every sample counts
                if not ok.any():
                    continue
                q = np.nanpercentile(c[:, ok], [25, 50, 75], axis=0)
                line = fmt.lstrip("osv^")
                ax.plot(e_grid[ok], q[1], line, color=color, lw=2.2 if m == "planner" else 1.6)
                if m in ("planner", "nguyen_t"):
                    ax.fill_between(e_grid[ok], q[0], q[2], color=color, alpha=0.18, lw=0)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"]); ax.minorticks_off()
            ax.set_yticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
            ax.set_xlim(0.2, 3); ax.set_ylim(0.15, 6)
            ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title("rough silicon" if cls == "silicon" else cls)
            if j == 0:
                ax.set_ylabel(f"{gain} gains\nscan time / time at 8 Hz")
            ax.text(0.96, 0.95, f"n = {len(sel)}", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    handles = [plt.Line2D([], [], color=c, ls=f.lstrip("osv^"), lw=2, label=n) for n, c, f in style.values()]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(style), frameon=False)
    axes[1, len(CLASSES) // 2].set_xlabel("image error / error of constant speed at 8 Hz", fontsize=11)
    fig.suptitle("Scan time needed for a given image error (median over samples; band: quartiles). Lower is better.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------
# running many cases
# ----------------------------------------------------------------------------------------------------------
def signature(shape) -> str:
    """Changes with everything a result depends on: settings above and the code of planner, samples, simulator."""
    cfg = [list(shape), PIXEL_NM, KI, CONST_RATES, PLAN_RATES, FIXED_RATES, SCALES, PRICES, NGUYEN_TUNED_NM,
           list(METHODS), TEST_SEED0]
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    for name in ("control/speed.py", "samples/microstructure.py", "samples/silicon.py", "sim/afm_sim.py", "sim/dilate.py",
                 "sim/world.py"):
        h.update((ROOT / "copilot" / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def case_list(seeds: int):
    """Seed by seed, so that a run stopped early covers every class and gain. Every class has its own seeds."""
    return [(cls, TEST_SEED0 * (i + 1) + s, gain) for s in range(seeds) for gain in GAINS
            for i, cls in enumerate(CLASSES)]


def read_rows(path: Path, sig: str) -> dict:
    rows = {}
    if path.exists():
        for text in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(text)
            except json.JSONDecodeError:                  # cut off by a crash
                continue
            if r.get("sig") == sig:
                rows[(r["cls"], r["seed"], r["gain"])] = r
    return rows


def run(cases, shape, *, workers: int, out: Path | None = None, budget_s: float = math.inf, log=print,
        stop_after: int | None = None) -> list[dict]:
    """Run the cases that are not yet in out/cases.jsonl. stop_after: stop after that many (for the self-check)."""
    t0 = time.perf_counter()
    sig = signature(shape)
    path = out / "cases.jsonl" if out else None
    done = read_rows(path, sig) if path else {}
    todo = [c for c in cases if c not in done]
    log(f"signature {sig}: {len(cases)} cases, {len(cases) - len(todo)} already done, {workers} workers")
    if stop_after is not None:
        todo = todo[:stop_after]
    sink = None
    if path:
        torn = path.exists() and path.stat().st_size > 0 and not path.read_bytes().endswith(b"\n")
        sink = open(path, "a", encoding="utf-8", newline="\n")
        if torn:
            sink.write("\n")
    walls = []
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            it, running, n = iter(todo), {}, 0
            while True:
                while len(running) < workers:
                    expected = max(walls) if walls else 0.0
                    if time.perf_counter() - t0 + expected > budget_s:
                        key = None
                    else:
                        key = next(it, None)
                    if key is None:
                        break
                    running[pool.submit(run_case, key, shape)] = key
                if not running:
                    break
                for f in wait(running, return_when=FIRST_COMPLETED).done:
                    key = running.pop(f)
                    n += 1
                    try:
                        row = f.result()
                    except Exception as exc:              # one bad case must not end a night's run
                        log(f"case {key} FAILED: {type(exc).__name__}: {exc}")
                        continue
                    row["sig"] = sig
                    walls.append(row["wall_s"])
                    if sink:
                        sink.write(json.dumps(row) + "\n")
                        sink.flush()
                        os.fsync(sink.fileno())
                    done[key] = row
                    log(f"{n}/{len(todo)} {key[0]} seed {key[1]} {key[2]}: {row['wall_s']:.1f} s")
    finally:
        if sink:
            sink.close()
    rows = [done[c] for c in cases if c in done]
    if walls:
        log(f"{len(walls)} cases in {time.perf_counter() - t0:.0f} s; mean {np.mean(walls):.1f} s per case and worker")
    if len(rows) < len(cases):
        log(f"{len(cases) - len(rows)} of {len(cases)} cases not done; the summary covers the finished ones")
    return rows


def write_csv(summary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows({k: f"{v:.4g}" if isinstance(v, float) else v for k, v in s.items()} for s in summary)


# ----------------------------------------------------------------------------------------------------------
# tuning (own seeds)
# ----------------------------------------------------------------------------------------------------------
def _tune_job(job):
    cls, seed, kind, value, ki = job
    smp = make_sample(cls, seed, "default", (256, 512), ki)
    if kind == "ki":
        return [run_scan(smp, sp.ConstantSpeed(r))[1] for r in REF_RATES]
    const = [run_scan(smp, sp.ConstantSpeed(r)) for r in CONST_RATES[2:]]
    u = price_unit(smp)
    if kind == "threshold":
        pts = [run_scan(smp, sp.NguyenRule(s, threshold_nm=value)) for s in SCALES[1:]]
    else:
        pts = [run_scan(smp, sp.SpeedPlanner(price=u * q, **{kind: value})) for q in PRICES[1:-1]]
    save = [100 * (1 - time_at(pts, e) / time_at(const, e))
            for e in (float(np.interp(r, CONST_RATES[2:], [p[1] for p in const])) for r in REF_RATES)]
    return save


def tune(workers: int, seeds: int) -> None:
    micro = [(c, TUNE_SEED0 + 10 * i + s) for i, c in enumerate(KINDS) for s in range(seeds)]
    sil = [("silicon", TUNE_SEED0 + 90 + s) for s in range(seeds)]
    sweeps = [("ki", micro, (4000.0, 6000.0, 8000.0, 10000.0, 11000.0, 11500.0, 12000.0)),
              ("ki", sil, (1400.0, 2800.0, 4000.0, 5600.0, 8000.0))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for kind, samples, values in sweeps:
            print(f"constant speed, rms error (nm) at {REF_RATES} Hz, geometric mean over {len(samples)} samples "
                  f"({samples[0][0]} ...)", flush=True)
            for v in values:
                e = np.array(list(pool.map(_tune_job, [(c, s, "ki", None, v) for c, s in samples])))
                print(f"  Ki {v:6.0f}: " + "  ".join(f"{x:.3f}" for x in np.exp(np.log(e).mean(axis=0))), flush=True)
        for kind, values in (("threshold", (0.3, 0.6, 1.0, 2.0)), ("widen_px", (3, (2, 8), (3, 12), (4, 16))), ("max_shift_px", (0, 24)),
                             ("value_floor", (1e-4, 1e-2))):
            print(f"{kind}: time saved (%) at equal error, mean over the {len(micro)} microstructure samples, Ki "
                  f"{KI['default']['micro']:.0f} / {KI['tuned']['micro']:.0f}", flush=True)
            for v in values:
                txt = []
                for g in GAINS:
                    s = np.array(list(pool.map(_tune_job, [(c, q, kind, v, KI[g]["micro"]) for c, q in micro])))
                    txt.append("  ".join(f"{x:5.1f}" for x in np.nanmean(s, axis=0)) + f" (n {int(np.isfinite(s).sum())})")
                print(f"  {str(v):<8}: " + "   |   ".join(txt), flush=True)


def resume_check(workers: int) -> int:
    """An interrupted run (stopped after 3 of 8 cases, last row cut in half) continues to the same table."""
    import tempfile

    shape, cases = (12, 256), [c for c in case_list(2) if c[0] in ("lines", "silicon")]
    quiet = lambda text: None
    whole = run(cases, shape, workers=workers, log=quiet)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        first = run(cases, shape, workers=workers, out=out, log=quiet, stop_after=3)
        f = out / "cases.jsonl"
        text = f.read_text(encoding="utf-8")
        f.write_text(text[:len(text) - len(text.splitlines()[-1]) // 2], encoding="utf-8")   # a crash while writing
        kept = len(read_rows(f, signature(shape)))
        second = run(cases, shape, workers=max(1, workers // 2), out=out, log=quiet)
        n_rows = len(read_rows(f, signature(shape)))
    a, b = summarise(whole), summarise(second)
    same = table(a) == table(b) and json.dumps(a) == json.dumps(b)
    ok = len(first) == 3 and kept == 2 and n_rows == len(cases) and same
    print(f"interrupted after {len(first)} of {len(cases)} cases, {kept} rows readable, continued to {n_rows}; table "
          f"{'identical to' if same else 'DIFFERS from'} the uninterrupted run")
    print("all checks passed" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="2 seeds, 64 lines, no files")
    ap.add_argument("--tune", action="store_true", help="print the sweeps behind the fixed settings")
    ap.add_argument("--selfcheck", action="store_true", help="an interrupted run ends with the same table")
    ap.add_argument("--out", type=Path, help="folder for the resumable run (outside the repo)")
    ap.add_argument("--budget-hours", type=float, default=math.inf)
    ap.add_argument("--seeds", type=int, help="samples per class (default 8; quick 2)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args(argv)
    workers = max(1, a.workers)
    if a.selfcheck:
        return resume_check(workers)
    if a.tune:
        tune(workers, a.seeds or 4)
        return 0
    seeds = a.seeds or (2 if a.quick else 8)
    if not 1 <= seeds <= TEST_SEED0:
        ap.error(f"--seeds must be 1 .. {TEST_SEED0}")
    shape = (64, 512) if a.quick else (256, 512)
    log_file = None
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        log_file = open(a.out / "bench.log", "a", encoding="utf-8")

    def log(text):
        print(text, flush=True)
        if log_file:
            log_file.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")
            log_file.flush()

    t0 = time.perf_counter()
    rows = run(case_list(seeds), shape, workers=workers, out=a.out, budget_s=3600 * a.budget_hours, log=log)
    if not rows:
        log("no finished case")
        return 1
    summary = summarise(rows)
    text = table(summary)
    print(text)
    if a.out:
        (a.out / "table.txt").write_text(text + "\n", encoding="utf-8")
        write_csv(summary, a.out / "summary.csv")
        figure(rows, a.out / "speed_vs_error.png")
    elif not a.quick:
        write_csv(summary, ROOT / "results" / "track_b" / "c1_speed_vs_error.csv")
        figure(rows, ROOT / "results" / "track_b" / "c1_speed_vs_error.png")
    log(f"finished in {time.perf_counter() - t0:.0f} s")
    if log_file:
        log_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
