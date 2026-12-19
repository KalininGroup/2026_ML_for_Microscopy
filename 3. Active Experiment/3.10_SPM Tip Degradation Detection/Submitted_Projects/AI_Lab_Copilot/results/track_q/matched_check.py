"""The contact rule with a test strip matched to the scanner against the rule with a fixed strip, on 90 simulated scanners. Run from the repo root:
conda run -n microhack python results/track_q/matched_check.py run <out.csv> <settings per case> <seed> [<seed> ...]
conda run -n microhack python results/track_q/matched_check.py report <out.csv> <report.txt>
Scanners and random settings as in `scanner_check.py`."""
import csv
import dataclasses
import itertools
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np


def job(task):
    f0, zeta, nx, loud, kind, seed, n = task
    from copilot.quality import tune_settings as ts
    from copilot.quality.tune_variants import matched_lost, signal_lost
    from copilot.sim.afm_sim import NoiseParams
    from copilot.sim.dilate import dilate_tips
    given = ts.sample(kind, seed, nx)
    px = given["pixel_size_nm"]
    ideal = dilate_tips(given["surface"], given["tip"], px)[:200]
    loop = dataclasses.replace(given["loop"], f0_hz=f0, zeta=zeta, sample_rate_hz=max(50e3, 5 * f0))
    noise = given.get("noise") or NoiseParams()
    noise = dataclasses.replace(noise, sensor_pm_rthz=loud * noise.sensor_pm_rthz)
    limit = 2 * zeta * 2 * math.pi * f0
    rng, rows = np.random.default_rng((seed, int(f0), int(100 * zeta), nx, loud, len(kind))), []
    for i in range(n):
        s = {"Ki": limit * float(2 ** rng.uniform(-5, 0.38)), "line_rate_hz": float(2 ** rng.uniform(-1, 4)), "Kp": float(rng.choice([0.0, rng.uniform(0, 0.5)])),
             "setpoint_nm": float(rng.choice([5.0, 2 ** rng.uniform(0, np.log2(10))]))}
        scan = lambda part, x, k: ts.simulated_scan(part, x, pixel_size_nm=px, loop=loop, noise=noise, scan_seed=(seed, i, k))
        d, strip = scan(ideal, s, 0), lambda x: scan(ideal[50:150], x, 1)
        rows.append(dict(f0=f0, zeta=zeta, nx=nx, noise=loud, sample=kind, seed=seed, **s, gain_of_limit=s["Ki"] / limit, lost=ts.lost_fraction(d),
                         fixed=int(signal_lost(d, strip, s) > ts.MAX_LOST), matched=int(matched_lost(d, strip, s, f0) > ts.MAX_LOST)))
    return rows


def report(path, out):
    import pandas as pd
    d = pd.read_csv(path)
    bad = d.lost > 0.01
    text = [f"{len(d)} scans, seeds {sorted(d.seed.unique().tolist())}. Missed: part of the scans that lose contact in over 1 % of the pixels. False: part of the good scans rejected."]
    for col in (None, "sample", "noise", "f0", "zeta", "nx"):
        for v in [None] if col is None else sorted(d[col].unique()):
            q = pd.Series(True, index=d.index) if col is None else d[col] == v
            text.append(f"{'all' if col is None else f'{col} {v}':24s}" + " | ".join(f"{w}: missed {100 * (q & bad & (d[w] == 0)).sum() / (q & bad).sum():5.1f} %, false {100 * (q & ~bad & (d[w] == 1)).sum() / (q & ~bad).sum():5.1f} %"
                                                                                       for w in ("fixed", "matched")) + f" | {(q & bad).sum()} bad, {(q & ~bad).sum()} good")
    for k in sorted(d["sample"].unique()):
        for l in (1, 3):
            q = (d["sample"] == k) & (d.noise == l)
            text.append(f"{f'{k}, noise x {l}':24s}" + " | ".join(f"{w}: missed {100 * (q & bad & (d[w] == 0)).sum() / (q & bad).sum():5.1f} %, false {100 * (q & ~bad & (d[w] == 1)).sum() / (q & ~bad).sum():5.1f} %" for w in ("fixed", "matched")))
    q = ~bad & (d.matched == 1)
    text.append(f"Good scans rejected by the matched rule: {q.sum()}; of these with 0.5 to 1 % of the pixels lost: {(q & (d.lost >= 0.005)).sum()}")
    Path(out).write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(text))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2], sys.argv[3])
        sys.exit()
    n, seeds = int(sys.argv[3]), [int(x) for x in sys.argv[4:]]
    tasks = [(*t, n) for t in itertools.product((3e3, 5e3, 10e3, 20e3, 30e3), (0.05, 0.1, 0.3), (256, 512, 1024), (1, 3), ("silicon", "microstructure", "spikes"), seeds)]
    with ProcessPoolExecutor(8) as pool, open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
        w = None
        for x in as_completed([pool.submit(job, t) for t in tasks]):
            rows = x.result()
            if w is None:
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
            w.writerows(rows)
