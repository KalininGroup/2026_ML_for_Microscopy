"""Does changing the scan speed make the tip-event detector raise false alarms, or hide events?

    conda run -n microhack python -m copilot.control.false_alarms --selfcheck
    conda run -n microhack python -m copilot.control.false_alarms --out DIR --scans N --workers W --budget-hours H
    conda run -n microhack python -m copilot.control.false_alarms --out DIR --table      # table of what is there
    conda run -n microhack python -m copilot.control.false_alarms --out DIR --follow-up  # frozen plan; same time, constant
    conda run -n microhack python -m copilot.control.false_alarms --why --scans 192      # official against const: the cause

Needs the Auburn emulator (env AUBURN_ROOT). DIR: outside the repo; `scans.jsonl` (one row per scan, flushed),
`run.log`, `table.txt`. A restart skips finished scans; rows of other code or settings (the signature) are ignored.

Detector: track A's `TipEventEstimator`, unchanged, at the model's one alarm level.
Every scan is one Auburn surface and one Auburn tip schedule (1024 x 1024, 1 or 5 nm/px), recorded in these arms:

  official   the emulator's own output (its descent limit, offsets, tilt, bow, drift, white noise)   (a)
  const      our feedback loop and noise, constant speed at the emulator's line rate                 (b)
  fixed      our loop, `SpeedPlanner` at the same time per line                                      (c)
  target     our loop, `SpeedPlanner` with the error of `const` as target; the line rate adapts      (d)
  const+, fixed+, target+    the same three recordings plus exactly the additive confounders of the official scan

The contact image, the line rate and the noise seed are the same in every arm. (Sensor noise is drawn per controller
sample, so with another speed profile the same draws fall on other pixels.) official -> const is the change of
simulator, const -> fixed / target is the control, and the "+" arms say whether missing confounders matter.

Seeds: `SEED0` + i, a range no list of track A uses (those are 1 to 6 million; the official ones are 64-bit draws);
analytic surfaces only, so no afMLevel or SimuScan image. Entries alternate clean and damaged; 96 consecutive ones
are balanced over class, pixel size and surface kind.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from copilot.contracts import LineRecord, ScanHeader
from copilot.control.speed import ConstantSpeed, SpeedPlanner
from copilot.detect import tip_event
from copilot.detect.estimator import TipEventEstimator
from copilot.detect.tip_event import TAU, TipEventDetector
from copilot.official import datasets
from copilot.sim.afm_sim import NOISE_OFF, AFMSim, LoopParams, NoiseParams, pixel_mean
from copilot.sim.world import SimWorld

ROOT = Path(__file__).resolve().parents[2]
SEED0, N_MAX = 7_000_000, 100_000
LIST = "control_false_alarms"
datasets.LISTS.setdefault(LIST, {"base": SEED0, "n": N_MAX, "classes": (0, 1, 0, 2, 0, 3, 0, 4)})
FREEZE_LINE = 96
ARMS = ("official", "const", "fixed", "target", "const+", "fixed+", "target+")
PAIRS = (("official", "const"), ("official", "const+"), ("const", "fixed"), ("const", "target"), ("const+", "fixed+"),
         ("const+", "target+"))
CLASS_NAMES = {1: "blunting", 2: "fracture", 3: "double tip", 4: "debris"}
FULL = (datasets.N, datasets.N)


# ----------------------------------------------------------------------------------------------------------
# one scan in all arms
# ----------------------------------------------------------------------------------------------------------
def detect(trace, retrace, px: float, onset: int) -> dict:
    """Track A's detector over a finished recording. onset: only used to note p_event just before it."""
    n, n_px = trace.shape
    est = TipEventEstimator()
    est.reset(ScanHeader.official({"scan_id": "x", "pixel_size_nm": px, "n_lines": n, "n_columns": n_px}))
    p, alarm, sigma, rec = np.empty(n), -1, np.empty(n), None
    for y in range(n):
        rec = est.step(LineRecord.official(y, trace[y], retrace[y], px))
        p[y] = rec.p_event
        sigma[y] = est._det._x[4]                         # the detector's own noise estimate of this line
        if rec.events:
            alarm = rec.events[0].line
    return {"alarm": int(alarm), "p_final": float(p[-1]),
            "p_before_onset": float(p[onset - 1]) if onset > 0 else None, "sigma_nm": float(np.median(sigma)),
            "class": int(np.argmax(rec.class_probs))}


def record(ideal, px: float, seed: int, ctl) -> tuple[np.ndarray, dict]:
    """Our loop under controller `ctl`: heights (2, n_lines, n_px) and what was scanned."""
    w = SimWorld(ideal, pixel_size_nm=px, loop=LoopParams(), noise=NoiseParams(), scan_seed=seed)
    ctl.reset(w.header)
    h, t, last = np.empty((2,) + ideal.shape), 0.0, None
    for k in range(ideal.shape[0]):
        last = w.step(ctl.plan(k, last))
        h[0, k], h[1, k] = last.height_trace, last.height_retrace
        t += last.line_duration_s
    e = h - pixel_mean(w.ideal)
    e -= e.mean(axis=2, keepdims=True)
    return h, {"time_s": t, "err_nm": float(np.sqrt(np.mean(e * e))), "ideal": digest(w.ideal),
               "noise_seed": w.header.scan_seed}


def digest(a) -> str:
    return hashlib.sha256(np.asarray(a, np.float32).tobytes()).hexdigest()[:16]


def confounders_of(lab: dict, scan: dict) -> np.ndarray:
    """(2, n, n): what the emulator added to this scan (drift, tilt, bow, line offsets, white noise)."""
    _, _, twin = datasets._sim()
    drop = lab["confounders"]["parachute_nm_per_px"] * 2.0 / lab["line_rate_hz"]
    return np.stack([scan[name].astype(np.float64) - twin._parachute(scan["ideal"].astype(np.float64), drop, back)
                     for back, name in enumerate(("height_trace", "height_retrace"))])


def recordings(i: int, shape=FULL):
    """(label, {arm: (heights, info)}) of entry i; shape: only the first lines and pixels (for the self-check)."""
    lab = datasets.label(LIST, i)
    scan = datasets.generate(lab)
    px, seed, rate = float(lab["pixel_size_nm"]), int(lab["seed"]), float(lab["line_rate_hz"])
    cut = (..., slice(shape[0]), slice(shape[1]))
    ideal, extra = scan["ideal"][cut], confounders_of(lab, scan)[cut]
    off = np.stack([scan["height_trace"], scan["height_retrace"]])[cut]
    e = off - pixel_mean(ideal.astype(np.float64))
    e -= e.mean(axis=2, keepdims=True)
    out = {"official": (off, {"time_s": shape[0] / rate, "err_nm": float(np.sqrt(np.mean(e * e))),
                              "ideal": digest(ideal), "noise_seed": seed})}
    out["const"] = record(ideal, px, seed, ConstantSpeed(rate))
    out["fixed"] = record(ideal, px, seed, SpeedPlanner(line_rate_hz=rate))
    out["target"] = record(ideal, px, seed, SpeedPlanner(target_error_nm=out["const"][1]["err_nm"], line_rate_hz=rate))
    for arm in ("const", "fixed", "target"):
        out[arm + "+"] = ((out[arm][0] + extra).astype(np.float32), dict(out[arm][1]))
    return lab, out


def run_scan(i: int, shape=FULL) -> dict:
    t0 = time.perf_counter()
    lab, rec = recordings(i, shape)
    px, onset = float(lab["pixel_size_nm"]), int(lab["onset_line"])
    return {"i": i, "seed": lab["seed"], "class": lab["degradation_class"], "onset": onset, "px": px,
            "kind": lab["sample_category"], "rate_hz": lab["line_rate_hz"], "n_lines": shape[0],
            "arms": {a: {**info, **detect(h[0], h[1], px, min(onset, shape[0]))} for a, (h, info) in rec.items()},
            "wall_s": time.perf_counter() - t0}


# ----------------------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % interval of a rate (Wilson score)."""
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    m, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (m - h) / d), min(1.0, (m + h) / d)


def paired_diff(only_new: int, only_old: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Difference of two rates on the same scans with its 95 % interval (Agresti and Min 2005: half a count
    added to each of the four cells)."""
    m, b, c = n + 2.0, only_new + 0.5, only_old + 0.5
    d = (b - c) / m
    se = math.sqrt(b + c - (b - c) ** 2 / m) / m
    return (only_new - only_old) / max(n, 1), d - z * se, d + z * se


def sign_p(a: int, b: int) -> float:
    """Two-sided exact sign test (McNemar) on a against b discordant pairs."""
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n) if n else 1.0


def outcome(row: dict, arm: str, key: str) -> str:
    """As the organisers count: an alarm before the onset line is premature, none at all is missed."""
    a = row["arms"][arm][key]
    if row["class"] == 0:
        return "alarm" if a >= 0 else "quiet"
    return "missed" if a < 0 else "premature" if a < row["onset"] else "valid"


def _med(x, fmt="{:.0f}") -> str:
    return fmt.format(float(np.median(x))) if len(x) else "-"


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def table(rows, arms=ARMS, pairs=PAIRS) -> str:
    rows = sorted(rows, key=lambda r: r["i"])
    clean, dam = [r for r in rows if r["class"] == 0], [r for r in rows if r["class"]]
    out = []
    for key, tau in (("alarm", TAU),):
        out.append(f"\nalarm level {tau}: {len(clean)} clean scans, {len(dam)} damaged scans")
        out.append(f"{'arm':<10}{'false alarms [95 %]':<26}{'1 nm/px':>9}{'5 nm/px':>9} |{'missed':>7}{'premat.':>8}"
                   f"{'delay':>7}{'cost':>6} |{'p_end clean':>12}{'sigma pm':>10}{'err nm':>8}{'time':>6}")
        for arm in arms:
            k = sum(outcome(r, arm, key) == "alarm" for r in clean)
            lo, hi = wilson(k, len(clean))
            per = []
            for px in (1.0, 5.0):
                sel = [r for r in clean if r["px"] == px]
                per.append(f"{sum(outcome(r, arm, key) == 'alarm' for r in sel)}/{len(sel)}")
            o = [outcome(r, arm, key) for r in dam]
            late = [r["arms"][arm][key] - r["onset"] for r, x in zip(dam, o) if x == "valid"]
            cost = [r["arms"][arm][key] - r["onset"] if x == "valid" else r["n_lines"] - r["onset"]
                    for r, x in zip(dam, o)]
            get = lambda q, sel=rows: [r["arms"][arm][q] for r in sel]
            rel = [r["arms"][arm]["time_s"] / r["arms"]["const"]["time_s"] for r in rows]
            out.append(f"{arm:<10}{f'{k}/{len(clean)} = {100 * k / max(len(clean), 1):.1f} % [{100 * lo:.1f}, {100 * hi:.1f}]':<26}"
                       f"{per[0]:>9}{per[1]:>9} |{o.count('missed'):>7}{o.count('premature'):>8}{_med(late):>7}"
                       f"{_med(cost):>6} |{_med(get('p_final', clean), '{:.2f}'):>12}"
                       f"{_med([1e3 * s for s in get('sigma_nm')]):>10}{_med(get('err_nm'), '{:.3f}'):>8}"
                       f"{_med(rel, '{:.2f}'):>6}")
        out.append("paired on the same scans, second arm against first. Clean: scans where only the second / only the "
                   "first alarms, difference of the false-alarm rate [95 %], sign test. Damaged: found in time only by "
                   "the second / only by the first, sign test; premature likewise; median change of the delay where both "
                   "find it, and its quartiles.")
        for a, b in pairs:
            x = [(outcome(r, a, key), outcome(r, b, key)) for r in clean]
            new, old = x.count(("quiet", "alarm")), x.count(("alarm", "quiet"))
            d, lo, hi = paired_diff(new, old, len(clean))
            y = [(outcome(r, a, key), outcome(r, b, key)) for r in dam]
            gain, loss = (sum(q[j] == "valid" != q[1 - j] for q in y) for j in (1, 0))
            pn, po = (sum(q[j] == "premature" != q[1 - j] for q in y) for j in (1, 0))
            dd = [r["arms"][b][key] - r["arms"][a][key] for r, q in zip(dam, y) if q == ("valid", "valid")]
            q = np.percentile(dd, [25, 75]) if dd else (math.nan, math.nan)
            out.append(f"{a + ' -> ' + b:<20} clean +{new} / -{old}, {100 * d:+.1f} % [{100 * lo:+.1f}, {100 * hi:+.1f}], "
                       f"p {sign_p(new, old):.3f} | found +{gain} / -{loss}, p {sign_p(gain, loss):.3f}; premature +{pn} / "
                       f"-{po}; delay {_med(dd, '{:+.0f}')} [{q[0]:+.0f}, {q[1]:+.0f}]")
    out.append("\nfinal score of clean scans (logit of p_event), change on the same scan: median [quartiles], share of scans "
               "that go up")
    for a, b in pairs:
        d = [_logit(r["arms"][b]["p_final"]) - _logit(r["arms"][a]["p_final"]) for r in clean]
        if d:
            q = np.percentile(d, [25, 50, 75])
            up, down = sum(v > 0 for v in d), sum(v < 0 for v in d)
            out.append(f"{a + ' -> ' + b:<20} {q[1]:+.2f} [{q[0]:+.2f}, {q[2]:+.2f}], up {up} / down {down}, sign test p "
                       f"{sign_p(up, down):.3f}")
    out.append(f"\ndamaged scans by class at {TAU}: missed / premature / median delay")
    out.append(f"{'arm':<10}" + "".join(f"{f'{v} (n {sum(r['class'] == c for r in dam)})':<22}" for c, v in CLASS_NAMES.items()))
    for arm in arms:
        cells = []
        for c in CLASS_NAMES:
            sel = [r for r in dam if r["class"] == c]
            o = [outcome(r, arm, "alarm") for r in sel]
            late = [r["arms"][arm]["alarm"] - r["onset"] for r, x in zip(sel, o) if x == "valid"]
            cells.append(f"{o.count('missed')} / {o.count('premature')} / {_med(late)}")
        out.append(f"{arm:<10}" + "".join(f"{s:<22}" for s in cells))
    out.append(f"\nclean false alarms by surface kind at {TAU}")
    kinds = sorted({r["kind"] for r in clean})
    out.append(f"{'arm':<10}" + "".join(f"{k:<18}" for k in kinds))
    for arm in arms:
        cells = []
        for k in kinds:
            sel = [r for r in clean if r["kind"] == k]
            cells.append(f"{sum(outcome(r, arm, 'alarm') == 'alarm' for r in sel)}/{len(sel)}")
        out.append(f"{arm:<10}" + "".join(f"{s:<18}" for s in cells))
    out.append("\ndelay: lines from onset to alarm, alarms in time only; cost: the organisers' latency (missed and premature "
               "count the lines left); sigma: the detector's noise estimate; err: height error against a perfect loop, line "
               "means removed; time: scan time relative to constant speed (official: without turnarounds)")
    return "\n".join(out)


# ----------------------------------------------------------------------------------------------------------
# many scans
# ----------------------------------------------------------------------------------------------------------
def signature(shape=FULL) -> str:
    """Changes with everything a row depends on: this file's recording part, planner, simulator, detector, model."""
    import inspect
    h = hashlib.sha256(json.dumps([list(shape), SEED0, TAU, list(datasets.LISTS[LIST]["classes"])]).encode())
    for f in (detect, record, confounders_of, recordings, run_scan):
        h.update(inspect.getsource(f).encode())
    for name in ("control/speed.py", "sim/afm_sim.py", "sim/world.py", "detect/tip_event.py", "detect/estimator.py",
                 "features/lines.py"):
        h.update((ROOT / "copilot" / name).read_bytes().replace(b"\r\n", b"\n"))
    h.update(tip_event.MODEL.read_bytes())
    return h.hexdigest()[:16]


def read_rows(path: Path, sig: str) -> dict:
    rows = {}
    if path.exists():
        for text in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(text)
            except json.JSONDecodeError:                  # cut off by a crash
                continue
            if r.get("sig") == sig:
                rows[r["i"]] = r
    return rows


def _one_thread() -> None:
    import numba
    numba.set_num_threads(1)


def run(scans, shape=FULL, *, workers: int, out: Path | None = None, budget_s: float = math.inf, log=print,
        stop_after: int | None = None) -> list[dict]:
    """Run the scans that are not yet in out/scans.jsonl. stop_after: only that many (for the self-check)."""
    t0 = time.perf_counter()
    sig = signature(shape)
    path = out / "scans.jsonl" if out else None
    done = read_rows(path, sig) if path else {}
    todo = [i for i in scans if i not in done]
    log(f"signature {sig}: {len(scans)} scans, {len(scans) - len(todo)} already done, {workers} workers")
    todo = todo[:stop_after]
    sink = None
    if path:
        torn = path.exists() and path.stat().st_size > 0 and not path.read_bytes().endswith(b"\n")
        sink = open(path, "a", encoding="utf-8", newline="\n")
        if torn:
            sink.write("\n")
    walls = []
    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=_one_thread) as pool:
            it, running = iter(todo), {}
            while True:
                while len(running) < workers:
                    late = time.perf_counter() - t0 + (max(walls) if walls else 0.0) > budget_s
                    i = None if late else next(it, None)
                    if i is None:
                        break
                    running[pool.submit(run_scan, i, shape)] = i
                if not running:
                    break
                for f in wait(running, return_when=FIRST_COMPLETED).done:
                    i = running.pop(f)
                    try:
                        row = f.result()
                    except Exception as exc:              # one bad scan must not end a night's run
                        log(f"scan {i} FAILED: {type(exc).__name__}: {exc}")
                        continue
                    row["sig"] = sig
                    walls.append(row["wall_s"])
                    if sink:
                        sink.write(json.dumps(row) + "\n")
                        sink.flush()
                        os.fsync(sink.fileno())
                    done[i] = row
                    log(f"scan {i} class {row['class']} onset {row['onset']} {row['px']:g} nm/px {row['kind']}: {row['wall_s']:.1f} s; "
                        + " ".join(f"{a} {v['alarm']}" for a, v in row["arms"].items()))
    finally:
        if sink:
            sink.close()
    rows = [done[i] for i in scans if i in done]
    if walls:
        log(f"{len(walls)} scans in {time.perf_counter() - t0:.0f} s; mean {np.mean(walls):.1f} s per scan and worker")
    if len(rows) < len(scans):
        log(f"{len(scans) - len(rows)} of {len(scans)} scans not done; the table covers the finished ones")
    return rows


# ----------------------------------------------------------------------------------------------------------
# why our loop at constant speed and the emulator differ (clean scans, no planner)
# ----------------------------------------------------------------------------------------------------------
WHY = {"official": "emulator output", "official, our noise": "emulator's descent limit, noise of our loop on a flat surface",
       "const": "our loop, our noise", "const + white": "plus the official white noise", "const + offsets": "plus the line offsets",
       "const + background": "plus tilt, bow and drift", "const + all": "plus all three (= const+)",
       "loop, official noise": "our loop without noise, plus all three"}


def why_scan(i: int) -> dict:
    """Alarm line and final p_event of one clean scan for each mixture of the two simulators."""
    lab = datasets.label(LIST, i)
    scan = datasets.generate(lab)
    _, _, twin = datasets._sim()
    px, seed, rate, ideal = float(lab["pixel_size_nm"]), int(lab["seed"]), float(lab["line_rate_hz"]), scan["ideal"]
    ny, nx = ideal.shape
    extra = confounders_of(lab, scan)
    c = twin.Confounders(**lab["confounders"])
    back = np.stack([twin._background(c, ny, nx, r) for r in (0, 1)])
    off = twin._pink(np.random.Generator(np.random.PCG64([seed, 5])), 2 * ny, c.line_noise_nm).reshape(ny, 2).T[:, :, None]
    white = extra - back - off
    assert abs(white.std() / c.sensor_noise_nm - 1) < 0.02     # the split is right: only white noise is left
    official = np.stack([scan["height_trace"], scan["height_retrace"]])
    const = record(ideal, px, seed, ConstantSpeed(rate))[0]
    flat = record(np.zeros_like(ideal), px, seed, ConstantSpeed(rate))[0]
    sim = AFMSim(LoopParams(), NOISE_OFF).scan_image(ideal, pixel_size_nm=px, line_rate_hz=rate)
    silent = np.stack([sim["height_trace"], sim["height_retrace"]])
    got = dict(zip(WHY, (official, official - extra + flat, const, const + white, const + off, const + back, const + extra,
                         silent + extra)))
    return {"i": i, "px": px, "kind": lab["sample_category"], "arms": {k: detect(h[0], h[1], px, -1) for k, h in got.items()}}


def why(n: int, workers: int) -> str:
    with ProcessPoolExecutor(max_workers=workers, initializer=_one_thread) as pool:
        rows = list(pool.map(why_scan, range(0, n, 2)))     # even entries are the clean ones
    out = [f"{len(rows)} clean scans, constant speed, alarm level {TAU}",
           f"{'recording':<24}{'false alarms [95 %]':<28}{'1 nm/px':>9}{'5 nm/px':>9}{'p_end':>7}{'sigma pm':>10}"]
    for k in WHY:
        hit = lambda sel: sum(r["arms"][k]["alarm"] >= 0 for r in sel)
        lo, hi = wilson(hit(rows), len(rows))
        per = [f"{hit(s)}/{len(s)}" for s in ([r for r in rows if r["px"] == px] for px in (1.0, 5.0))]
        out.append(f"{k:<24}{f'{hit(rows)}/{len(rows)} = {100 * hit(rows) / len(rows):.1f} % [{100 * lo:.1f}, {100 * hi:.1f}]':<28}"
                   f"{per[0]:>9}{per[1]:>9}{np.median([r['arms'][k]['p_final'] for r in rows]):>7.2f}"
                   f"{1e3 * np.median([r['arms'][k]['sigma_nm'] for r in rows]):>10.0f}   {WHY[k]}")
    return "\n".join(out)


class FrozenPlanner(SpeedPlanner):
    """Fixed-time planner that holds its plan from line FREEZE_LINE on, before the detector may first alarm (103 for model_v1 and
    model_v2; a model with a soft warm-up can alarm earlier, so there this no longer holds)."""

    def plan(self, line, last):
        if line == FREEZE_LINE:
            self.freeze()
        return super().plan(line, last)


def follow_up_scan(row: dict) -> dict:
    """Two more arms for a finished scan: `frozen`, and `fast` = constant speed in the scan time `target` took."""
    lab = datasets.label(LIST, row["i"])
    scan = datasets.generate(lab)
    px, seed, extra = row["px"], row["seed"], confounders_of(lab, scan)
    assert digest(scan["ideal"]) == row["arms"]["const"]["ideal"]
    fast = 1.0 / (row["arms"]["target"]["time_s"] / row["n_lines"] - 2 * 0.005)      # without the two turnarounds
    arms = dict(row["arms"])
    for name, ctl in (("frozen", FrozenPlanner(line_rate_hz=row["rate_hz"])), ("fast", ConstantSpeed(fast))):
        h, info = record(scan["ideal"], px, seed, ctl)
        for arm, x in ((name, h), (name + "+", (h + extra).astype(np.float32))):
            arms[arm] = {**info, **detect(x[0], x[1], px, row["onset"])}
    return {**row, "arms": arms}


def follow_up(out: Path, workers: int) -> str:
    rows = sorted(read_rows(out / "scans.jsonl", signature()).values(), key=lambda r: r["i"])
    with ProcessPoolExecutor(max_workers=workers, initializer=_one_thread) as pool:
        rows = list(pool.map(follow_up_scan, rows))
    (out / "follow_up.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    arms = [a + s for s in ("", "+") for a in ("const", "fixed", "frozen", "target", "fast")]
    pairs = [(a + s, b + s) for s in ("", "+") for a, b in (("const", "frozen"), ("fixed", "frozen"), ("const", "fast"),
                                                             ("fast", "target"))]
    return table(rows, arms, pairs)


# ----------------------------------------------------------------------------------------------------------
# self-check
# ----------------------------------------------------------------------------------------------------------
def self_check(workers: int) -> int:
    import tempfile

    t0, fails = time.perf_counter(), []

    def report(tag, ok, text):
        print(f"{'ok  ' if ok else 'FAIL'} ({tag}) {text}", flush=True)
        if not ok:
            fails.append(tag)

    shape, scans = (140, 256), [0, 2, 49, 81]         # all have structure in this corner
    strip = lambda rows: json.dumps([{k: v for k, v in r.items() if k not in ("wall_s", "sig")} for r in rows])
    quiet = lambda text: None

    # (a) seeds
    spans = [(v["base"], v["base"] + v["n"]) for k, v in datasets.LISTS.items() if k != LIST]
    off = {e["labels"][k] for s in ("train", "val") for e in datasets.load_entries(s)
           for k in ("seed", "tip_seed", "surface_seed") if k in e["labels"]}
    combos = {(x["degradation_class"], x["pixel_size_nm"], x["sample_category"], i % 2)
              for i in range(96) for x in [datasets.label(LIST, i)]}
    report("a", all(hi <= SEED0 or lo >= SEED0 + N_MAX for lo, hi in spans)
           and not any(SEED0 <= s < SEED0 + N_MAX for s in off) and len(combos) == 60,
           f"seeds {SEED0}..{SEED0 + N_MAX - 1}: no overlap with track A's lists or the official train and val seeds; 96 "
           f"entries cover every class x pixel size x kind")

    # (b) pairing, (c) the arms are what they claim to be
    lab, rec = recordings(81, shape)
    info = {a: v[1] for a, v in rec.items()}
    other = recordings(49, shape)[1]
    again = datasets.generate(datasets.label(LIST, 81))
    same = {(v["ideal"], v["noise_seed"]) for v in info.values()}
    report("b", same == {(digest(again["ideal"][:shape[0], :shape[1]]), lab["seed"])}
           and other["const"][1]["ideal"] != info["const"]["ideal"],
           "all arms scan the same contact image (surface and tip per line) with the same noise seed; another entry differs")
    h = {a: np.asarray(v[0], np.float64) for a, v in rec.items()}
    extra = h["const+"] - h["const"]
    ok = (np.abs(h["fixed+"] - h["fixed"] - extra).max() < 1e-4 and np.abs(h["target+"] - h["target"] - extra).max() < 1e-4
          and np.abs(h["official"] - extra - h["const"]).mean() < 1.0
          and np.abs(h["fixed"] - h["const"]).max() > 1e-3 and np.abs(h["target"] - h["const"]).max() > 1e-3)
    dt = abs(info["fixed"]["time_s"] - info["const"]["time_s"]) / shape[0]
    report("c", ok and dt < 4.1e-5, f"'+' arms add the same official confounders ({extra.std():.2f} nm rms); fixed takes the "
           f"time of const (within {1e6 * dt:.0f} us per line), target {info['target']['time_s'] / info['const']['time_s']:.2f} x; "
           f"error const {info['const']['err_nm']:.3f}, fixed {info['fixed']['err_nm']:.3f}, target {info['target']['err_nm']:.3f} nm")

    # (d) the detector path on one full damaged scan against the bare detector class
    lab = datasets.label(LIST, 3)
    s = datasets.generate(lab)
    det = TipEventDetector({"pixel_size_nm": lab["pixel_size_nm"], "n_columns": s["ideal"].shape[1]})
    p = np.array([det.step(y, s["height_trace"][y], s["height_retrace"][y])[0] for y in range(s["ideal"].shape[0])])
    first = int(np.flatnonzero(p >= TAU)[0]) if (p >= TAU).any() else -1
    d = detect(s["height_trace"], s["height_retrace"], lab["pixel_size_nm"], lab["onset_line"])
    report("d", d["alarm"] == first and d["p_final"] == p[-1],
           f"the alarm line equals the bare detector's on a full official scan (class {lab['degradation_class']}, onset "
           f"{lab['onset_line']}, alarm {first})")

    # (e) determinism and resume
    whole = run(scans, shape, workers=workers, log=quiet)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        a = run(scans, shape, workers=workers, out=out, log=quiet, stop_after=2)
        f = out / "scans.jsonl"
        text = f.read_text(encoding="utf-8")
        f.write_text(text[:len(text) - len(text.splitlines()[-1]) // 2], encoding="utf-8")   # a crash while writing
        kept = len(read_rows(f, signature(shape)))
        b = run(scans, shape, workers=1, out=out, log=quiet)
        n = len(read_rows(f, signature(shape)))
    report("e", len(whole) == 4 and strip(whole) == strip(b) and table(whole) == table(b) and (len(a), kept, n) == (2, 1, 4),
           f"stopped after {len(a)} of 4 scans with the last row torn ({kept} readable), continued with another number of "
           f"workers to {n}: rows and table identical to an uninterrupted run")

    # (f) statistics on known cases
    lo, hi = wilson(1, 20)
    d0, d1, d2 = paired_diff(0, 0, 100)
    report("f", abs(lo - 0.0089) < 5e-4 and abs(hi - 0.2361) < 5e-4 and sign_p(5, 0) == 0.0625 and d0 == 0 and d1 < 0 < d2
           and wilson(0, 50)[0] == 0.0, "Wilson interval of 1/20, sign test 5:0, paired difference with no discordant scan")

    print(f"self-check took {time.perf_counter() - t0:.0f} s")
    print(f"FAILED ({', '.join(fails)})" if fails else "all checks passed")
    return 1 if fails else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--out", type=Path, help="folder for the resumable run (outside the repo)")
    ap.add_argument("--scans", type=int, default=96, help="number of scans, half of them clean")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--budget-hours", type=float, default=math.inf)
    ap.add_argument("--table", action="store_true", help="only print the table of the finished scans")
    ap.add_argument("--follow-up", action="store_true", help="frozen plan and equally fast constant speed, for the scans in DIR")
    ap.add_argument("--why", action="store_true", help="clean scans: which difference between the simulators matters")
    a = ap.parse_args(argv)
    if a.selfcheck:
        return self_check(max(1, min(a.workers, 4)))
    if a.why:
        print(why(a.scans, max(1, a.workers)))
        return 0
    if not a.out:
        ap.error("give --out DIR or --selfcheck")
    if not 1 <= a.scans <= N_MAX:
        ap.error(f"--scans must be 1 .. {N_MAX}")
    if a.out.resolve().is_relative_to(ROOT):
        ap.error("--out must lie outside the repo")
    if a.table:
        print(table(read_rows(a.out / "scans.jsonl", signature()).values()))
        return 0
    if a.follow_up:
        text = follow_up(a.out, max(1, a.workers))
        print(text)
        (a.out / "follow_up.txt").write_text(text + "\n", encoding="utf-8")
        return 0
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "run.log", "a", encoding="utf-8") as f:
        def log(text):
            print(text, flush=True)
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")
            f.flush()

        order = [i for b in range(0, a.scans, 96) for j in range(96) if (i := b + 37 * j % 96) < a.scans]   # a run cut short stays mixed
        rows = run(order, workers=max(1, a.workers), out=a.out, budget_s=3600 * a.budget_hours, log=log)
        if not rows:
            log("no finished scan")
            return 1
        text = table(rows)
        print(text)
        (a.out / "table.txt").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
