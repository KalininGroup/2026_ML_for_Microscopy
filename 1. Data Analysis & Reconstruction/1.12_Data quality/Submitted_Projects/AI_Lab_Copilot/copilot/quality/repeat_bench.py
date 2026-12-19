"""Does the one-scan prediction of `repeat` hold when scan settings and noise change? (simulation, resumable)

The real repeat scans were all taken with nearly the same settings. Here one spot is scanned twice with the same
settings and independent noise, over many settings. Per pair one CSV row:
    meas_*    measured agreement of the two combined images per band of detail size (the judge)
    pred_*    the prediction, geometric mean of the two single-scan curves
    true_*    agreement of scan 1 with the noise-free image (pixel mean): what neither of the others can know
    trusted_* detail size where each curve falls below 0.5, and the noise and lag grades of scan 1
Both scans see the same pixel grid, so no registration is involved; `align` is tested on its own in `repeat`.

Axes around the two baselines of `bench` (silicon and microstructure): the grid sensor noise x Ki x line rate, and one
at a time vibration (50 Hz and a frequency locked to the line rate, which repeats in every line), slow line wander
and tip radius. Rows are keyed by their parameters; a stopped run continues where it ended.

    conda run -n microhack python -m copilot.quality.repeat_bench --out <dir outside the repo> [--workers 8]
        [--seeds 5] [--budget-min 120] [--limit N] [--report]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from copilot.quality import bench
from copilot.quality.repeat import EDGES_NM, band_agreement, combine, level, predict, trusted_nm

BANDS = [f"{hi:g}" for hi in EDGES_NM[:-1]]


def plan(n_seeds: int) -> list[dict]:
    runs: dict[str, dict] = {}
    for seed in range(1, n_seeds + 1):
        for cls in bench.CLASSES:
            base = {**bench.BASELINES[cls], "seed": seed}
            s = base["sensor_pm_rthz"]
            over = [("grid", {"sensor_pm_rthz": s * f, "Ki": ki, "line_rate_hz": r}) for f in (0.25, 0.5, 1, 2, 4)
                    for ki in (500.0, 1400.0, 4000.0, 8000.0) for r in (1.0, 2.0, 4.0, 8.0)]
            over += [("vibration", {"vib_nm": v, "vib_hz": 50.3}) for v in (0.05, 0.1, 0.2, 0.5)]
            over += [("vibration locked", {"vib_nm": v, "vib_hz": 50.0}) for v in (0.05, 0.1, 0.2, 0.5)]
            over += [("wander", {"flicker_nm": v}) for v in (0.0, 0.4, 1.6)]
            over += [("tip", {"tip_radius_nm": v}) for v in (2.0, 5.0, 20.0, 40.0, 80.0)]
            for axis, o in over:
                p = {**base, **o}
                key = json.dumps(p, sort_keys=True)
                runs.setdefault(key, {"key": key, "axis": axis, "params": p})
    return list(runs.values())


def run(task: dict) -> dict:
    from dataclasses import replace

    from copilot.contracts import TipParams
    from copilot.quality.score import quality_score
    from copilot.sim.afm_sim import LoopParams, NoiseParams, pixel_mean, scan_image
    from copilot.sim.dilate import dilate_tips

    p = task["params"]
    px = p["pixel_nm"]
    surface, _ = bench._surface(p["cls"], (p["n_px"], p["n_px"]), px, p["seed"])
    ideal = dilate_tips(surface, TipParams(radius_nm=p["tip_radius_nm"]), px)
    noise = NoiseParams(sensor_pm_rthz=p["sensor_pm_rthz"], readout_nm=p["readout_nm"], drift_nm_s=p["drift_nm_s"],
                        vibration=((p["vib_nm"], p["vib_hz"], None),) if p["vib_nm"] > 0 else (),
                        flicker_nm=p["flicker_nm"], flicker_band_hz=(p["flicker_lo_hz"], p["flicker_hi_hz"]))
    scans = [scan_image(ideal, pixel_size_nm=px, line_rate_hz=p["line_rate_hz"], loop=LoopParams(Ki=p["Ki"], Kp=p["Kp"]),
                        noise=replace(noise), scan_seed=10 * p["seed"] + k, turnaround_s=0.0) for k in (1, 2)]
    pairs = [(s["height_trace"], s["height_retrace"]) for s in scans]
    cut = (slice(12, -12), slice(12, -12))
    images = [combine(*q)[cut] for q in pairs]
    preds = [predict(*(a[cut] for a in q), px)["curve"] for q in pairs]
    truth = level(np.array([pixel_mean(row) for row in ideal]))[cut]
    curves = {"meas": band_agreement(*images, px), "pred": np.sqrt(preds[0] * preds[1]),
              "true": band_agreement(images[0], truth, px)}
    q = quality_score(*pairs[0], scans[0]["error_trace"], scans[0]["error_retrace"], pixel_size_nm=px)
    row = {"key": task["key"], "axis": task["axis"], **p}
    for name, curve in curves.items():
        row.update({f"{name}_{b}": float(v) for b, v in zip(BANDS, curve)})
        row[f"trusted_{name}"] = trusted_nm(curve)
    row.update(noise_grade=q["noise_grade"], lag_grade=q["lag_grade"], lost=float(scans[0]["out_of_contact_frac"].mean()))
    return row


def report(path: Path) -> None:
    from scipy.stats import spearmanr

    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    print(f"{len(rows)} pairs. Prediction minus measured agreement over all bands, and Spearman rho of both")
    for cls in bench.CLASSES:
        for axis in dict.fromkeys(r["axis"] for r in rows):
            q = [r for r in rows if r["cls"] == cls and r["axis"] == axis]
            if not q:
                continue
            m, p, t = (np.array([[float(r[f"{k}_{b}"]) for b in BANDS] for r in q]) for k in ("meas", "pred", "true"))
            d = p - m
            rho = spearmanr(m.mean(1), p.mean(1))[0] if len(q) > 2 else float("nan")
            print(f"{cls:10s} {axis:17s} n {len(q):4d} | median {np.median(d):+.3f}, |dev| median {np.median(abs(d)):.3f}, "
                  f"90 % {np.percentile(abs(d), 90):.3f} | mean agreement {m.mean(1).min():.2f}-{m.mean(1).max():.2f}, rho {rho:.2f}"
                  f" | with the truth: mean {t.mean():.2f} against measured {m.mean():.2f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m copilot.quality.repeat_bench")
    ap.add_argument("--out", required=True, help="results folder, outside the repo")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budget-min", type=float, default=120.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--report", action="store_true", help="only print the report of the existing rows")
    args = ap.parse_args(argv)
    out, repo = Path(args.out).resolve(), Path(__file__).resolve().parents[2]
    if out == repo or repo in out.parents:
        ap.error("the results folder must be outside the repo")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "pairs.csv"
    if args.report:
        report(path)
        return 0
    runs = plan(args.seeds)
    done = {r["key"] for r in csv.DictReader(open(path, newline="", encoding="utf-8"))} if path.exists() else set()
    todo = [r for r in runs if r["key"] not in done][:args.limit]
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    def log(text):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}"
        print(line, flush=True)
        with open(out / "log.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(f"start: {len(runs)} pairs in the plan, {len(runs) - len(todo)} done or left out, {len(todo)} to do, "
        f"{args.workers} workers, budget {args.budget_min} min")
    t0, n, failed, queue, new = time.time(), 0, 0, iter(todo), not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f, ProcessPoolExecutor(args.workers) as pool:
        writer, pending = None, set()
        while True:
            while len(pending) < 2 * args.workers and time.time() - t0 < 60 * args.budget_min:
                task = next(queue, None)
                if task is None:
                    break
                pending.add(pool.submit(run, task))
            if not pending:
                break
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                try:
                    row = fut.result()
                except Exception as exc:
                    failed += 1
                    log(f"FAILED: {exc!r}")
                    continue
                if writer is None:
                    writer = csv.DictWriter(f, list(row))
                    if new:
                        writer.writeheader()
                writer.writerow(row)
                f.flush()
                n += 1
                if n % 50 == 0:
                    log(f"{n}/{len(todo)} pairs, about {(time.time() - t0) / n * (len(todo) - n) / 60:.0f} min left")
    log(f"end: {n} pairs written, {failed} failed, {len(todo) - n - failed} not run, {(time.time() - t0) / 60:.1f} min")
    if n or done:
        report(path)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
