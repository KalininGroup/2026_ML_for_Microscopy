"""What the search of `copilot.quality.tune_settings` itself costs (simulation): highest line rate tried, and after how many further
scans the time spent on the search is won back. Same runs as "all four" in `tune_report.py`, from the default settings. Run from the repo root:
conda run -n microhack python results/track_q/tune_cost.py <first seed> <number of seeds>"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np


def job(task):
    kind, seed = task
    from copilot.quality import tune_settings as ts
    out = ts.optimise(**ts.sample(kind, seed), seed=seed)
    t = np.array([m["s_per_line"] for m in out["tried"]])
    saved = t[0] - out["best"]["s_per_line"]
    return (kind, max(m["settings"]["line_rate_hz"] for m in out["tried"]), out["best"]["settings"]["line_rate_hz"], len(t),
            float(t.sum() / saved) if saved > 0 else float("inf"))


if __name__ == "__main__":
    from copilot.quality.tune_settings import SAMPLES
    first, n = int(sys.argv[1]), int(sys.argv[2])
    with ProcessPoolExecutor(7) as pool:
        rows = list(pool.map(job, [(k, s) for k in SAMPLES for s in range(first, first + n)]))
    for kind in SAMPLES:
        r = np.array([x[1:] for x in rows if x[0] == kind])
        print(f"{kind}: highest rate tried {r[:, 0].max():.2f} Hz, highest chosen {r[:, 1].max():.2f} Hz, scans {np.median(r[:, 2]):.0f}, "
              f"search won back after {np.median(r[:, 3]):.0f} ({r[:, 3].min():.0f}-{r[:, 3].max():.0f}) further scans")
