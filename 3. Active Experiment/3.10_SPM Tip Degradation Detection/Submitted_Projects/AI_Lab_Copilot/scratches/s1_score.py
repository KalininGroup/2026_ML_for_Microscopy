"""Score the learned speed planner once on the test seeds, with bench.py's measure.

    conda run -n microhack python scratches/s1_score.py --weights W.pt --out F:/MicroHack_speednet/score [--seeds 8]
    (--split val scores on validation seeds instead, for development; the test split is run once at the end)

Test seeds (fixed 2026-12-17 before training): TEST_SEED0 + 1000 * class number + 0..7, both gain settings.
Per case: constant speed at bench.CONST_RATES, rule planner and network planner in target mode at the constant-speed
errors of bench.PLAN_RATES, Nguyen's rule with the tuned threshold, and "preview" (rule allocation on the true next
line, the ceiling of a perfect prediction). Time saved = 1 - time of the method / time of constant speed at equal
image error (bench.time_at), at the error of constant speed at 4, 8 and 16 Hz; median and quartiles over seeds.
Contact: median change of the peak deflection per line at equal error (bench's peak_deflection_change).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.control import bench, speed as sp                       # noqa: E402
from copilot.control.speed_net import TEST_SEED0, TRAIN_SEED0, NetPlanner  # noqa: E402

from copilot.quality.tune_settings import MAX_LOST                      # noqa: E402

METHODS = ("planner", "net", "fixed", "net_fixed", "nguyen_t", "preview")   # fixed: fixed line time (track B: the honest mode)


def scan(smp, ctl):
    """bench.run_scan's numbers plus contact: mean out_of_contact_frac over the scan, share of lines above 1 %."""
    out, _, acts = bench.run_scan(smp, ctl, keep=True)
    lost = np.array([r.diag["out_of_contact_frac"] for _, r in acts])
    return out + [float(lost.mean()), float((lost > 0.01).mean())]


def at_error(points, e, col):
    """Value of column `col` at the fastest operating point whose error is <= e (no interpolation: may be 0)."""
    ok = [p for p in points if p[1] <= e]
    return min(ok, key=lambda p: p[0])[col] if ok else math.nan


def case(job):
    cls, seed, gain, weights = job
    t0 = time.perf_counter()
    smp = bench.make_sample(cls, seed, gain, (256, 512))
    pts = {"const": [scan(smp, sp.ConstantSpeed(r)) for r in bench.CONST_RATES]}
    ce = [p[1] for p in pts["const"]]
    targets = [float(np.interp(r, bench.CONST_RATES, ce)) for r in bench.PLAN_RATES]
    pts["planner"] = [scan(smp, sp.SpeedPlanner(target_error_nm=t)) for t in targets]
    pts["net"] = [scan(smp, NetPlanner(weights, target_error_nm=t)) for t in targets]
    pts["fixed"] = [scan(smp, sp.SpeedPlanner(line_rate_hz=r)) for r in bench.FIXED_RATES]
    pts["net_fixed"] = [scan(smp, NetPlanner(weights, line_rate_hz=r)) for r in bench.FIXED_RATES]
    pts["nguyen_t"] = [scan(smp, sp.NguyenRule(s, threshold_nm=bench.NGUYEN_TUNED_NM)) for s in bench.SCALES]
    u = bench.price_unit(smp)
    pts["preview"] = [scan(smp, bench.Oracle(smp["ideal"], smp["ki"], u * q)) for q in bench.PRICES]
    return {"cls": cls, "seed": seed, "gain": gain, "points": pts, "wall_s": time.perf_counter() - t0}


def summary(rows) -> str:
    out = []
    for gain in bench.GAINS:
        for ref in bench.REF_RATES:
            out.append(f"\n{gain} gains, error of constant speed at {ref:g} Hz: time saved %, median [quartiles] n; "
                       f"pk: peak deflection change % (median); lost: mean out-of-contact share / scans over MAX_LOST")
            out.append(f"{'class':<10}" + "".join(f"{m:<44}" for m in METHODS))
            for cls in bench.CLASSES:
                sel = [r for r in rows if r["gain"] == gain and r["cls"] == cls]
                if not sel:
                    continue
                cells = []
                for m in METHODS:
                    save, peak, lost, rej = [], [], [], []
                    for r in sel:
                        c, q = r["points"]["const"], r["points"][m]
                        e = float(np.interp(ref, bench.CONST_RATES, [p[1] for p in c]))
                        tq = bench.time_at(q, e)
                        if math.isfinite(tq):
                            save.append(100 * (1 - tq / bench.time_at(c, e)))
                            peak.append(100 * (bench.time_at(q, e, 5) / bench.time_at(c, e, 5) - 1))
                            lost.append(at_error(q, e, 8))
                            rej.append(at_error(q, e, 8) > MAX_LOST)
                    cells.append(f"{np.median(save):.0f} [{np.percentile(save, 25):.0f}, {np.percentile(save, 75):.0f}] "
                                 f"n{len(save)} pk{np.median(peak):+.0f} lost{100 * np.mean(lost):.2f}%/{sum(rej)}" if save else "not reached")
                out.append(f"{cls:<10}" + "".join(f"{c:<44}" for c in cells))
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--split", choices=("test", "val"), default="test")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    s0 = TEST_SEED0 if a.split == "test" else TRAIN_SEED0 + 44       # val: the training run's held-out seeds 44..47
    jobs = [(cls, s0 + 1000 * i + s, g, a.weights) for s in range(a.seeds) for i, cls in enumerate(bench.CLASSES)
            for g in bench.GAINS]
    t0, rows = time.perf_counter(), []
    with ProcessPoolExecutor(a.workers) as pool, open(a.out / f"cases_{a.split}.jsonl", "a", encoding="utf-8") as f:
        for k, r in enumerate(pool.map(case, jobs, chunksize=1)):
            r["weights"] = str(a.weights)
            f.write(json.dumps(r) + "\n")
            f.flush()
            rows.append(r)
            if k % 14 == 0:
                print(f"{k + 1}/{len(jobs)} {time.perf_counter() - t0:.0f} s", flush=True)
    text = summary(rows)
    print(text)
    (a.out / f"table_{a.split}.txt").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
