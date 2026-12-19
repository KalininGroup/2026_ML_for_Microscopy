"""Does the contact rule of `copilot.quality.tune_variants` hold for other scanners? Simulation. Run from the repo root:
conda run -n microhack python results/track_q/scanner_check.py run <out.csv> [settings per case, default 24]
conda run -n microhack python results/track_q/scanner_check.py report <out.csv> <report.txt>

Scanners: resonance 3, 5, 10, 20, 30 kHz x damping ratio 0.05, 0.1, 0.3 x 256, 512, 1024 px per line x sensor noise as in the sample preset and 3 times that.
Per scanner, sample type and seed: random gains (integral gain 3 % to 130 % of the stability limit of that scanner, P gain 0 or up to 0.5), speed and setpoint.
The strip is scanned at several speeds. RATIO = pixels per second over the resonance; the rule as frozen (8 Hz, 400 px, 10 kHz) has 0.64.
Seeds 1, 2 are for choosing a ratio, seeds 921, 922 for checking it."""
import csv
import dataclasses
import itertools
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

RATIO = (0.32, 0.45, 0.64, 0.9, 1.28, 1.8)
CHOOSE, CHECK = (1, 2), (921, 922)


def job(task):
    f0, zeta, nx, loud, kind, seed, n = task
    from copilot.quality import tune_settings as ts
    from copilot.quality.tune_variants import STRIP, contact_alarm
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
    look = {"tail_min": STRIP["tail_min"], "peak_max": STRIP["peak_max"]}
    for i in range(n):
        s = {"Ki": limit * float(2 ** rng.uniform(-5, 0.38)), "line_rate_hz": float(2 ** rng.uniform(-1, 4)), "Kp": float(rng.choice([0.0, rng.uniform(0, 0.5)])),
             "setpoint_nm": float(rng.choice([5.0, 2 ** rng.uniform(0, np.log2(10))]))}
        scan = lambda part, hz, k: ts.simulated_scan(part, dict(s, line_rate_hz=hz), pixel_size_nm=px, loop=loop, noise=noise, scan_seed=(seed, i, k))
        d = scan(ideal, s["line_rate_hz"], 0)
        a = contact_alarm(d["error_trace"], d["error_retrace"], s["setpoint_nm"])
        row = dict(f0=f0, zeta=zeta, nx=nx, noise=loud, sample=kind, seed=seed, **s, gain_of_limit=s["Ki"] / limit, lost=ts.lost_fraction(d), alone=int(a["lost"] > ts.MAX_LOST))
        for name, hz in [("8hz", 8.0)] + [(f"r{r}", r * f0 / (2 * nx)) for r in RATIO]:
            e = scan(ideal[50:150], hz, 1)
            row[name] = int(contact_alarm(e["error_trace"], e["error_retrace"], s["setpoint_nm"], **look)["ringing"])
        rows.append(row)
    return rows


def report(path, out):
    import pandas as pd
    d = pd.read_csv(path)
    bad, ways = d.lost > 0.01, ["8hz"] + [f"r{r}" for r in RATIO]
    show = lambda q, al: f"missed {100 * (q & bad & ~al).sum() / max((q & bad).sum(), 1):5.1f} % of {(q & bad).sum():5d}, false {100 * (q & ~bad & al).sum() / max((q & ~bad).sum(), 1):5.1f} % of {(q & ~bad).sum():5d}"
    every = pd.Series(True, index=d.index)
    alarm = {"scan alone": d.alone == 1, **{w: (d.alone == 1) | (d[w] == 1) for w in ways}}
    text = [f"{len(d)} scans. 8hz: strip at 8 Hz as frozen. r: strip at this ratio of pixel rate to resonance."]
    for name, q in (("seeds for choosing", d.seed.isin(CHOOSE)), ("seeds for checking", d.seed.isin(CHECK))):
        text += ["", name] + [f"  {w:10s} {show(q, al)}" for w, al in alarm.items()]
    for col in ("f0", "zeta", "nx", "noise", "sample"):
        text += ["", f"by {col}, seeds for checking"]
        for v in d[col].unique():
            q = d.seed.isin(CHECK) & (d[col] == v)
            text += [f"  {col} {v!s:15s} {w:10s} {show(q, alarm[w])}" for w in ["scan alone"] + ways]
    Path(out).write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(text))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2], sys.argv[3])
        sys.exit()
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    tasks = [(*t, n) for t in itertools.product((3e3, 5e3, 10e3, 20e3, 30e3), (0.05, 0.1, 0.3), (256, 512, 1024), (1, 3), ("silicon", "microstructure", "spikes"), CHOOSE + CHECK)]
    np.random.default_rng(0).shuffle(tasks)
    tasks = [(float(a), float(b), int(c), int(e), str(k), int(s), int(m)) for a, b, c, e, k, s, m in tasks]
    with ProcessPoolExecutor(8) as pool, open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
        w = None
        for i, x in enumerate(as_completed([pool.submit(job, t) for t in tasks])):
            rows = x.result()
            if w is None:
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
            w.writerows(rows)
            f.flush()
            if i % 20 == 19:
                print(f"{i + 1} of {len(tasks)}", flush=True)
