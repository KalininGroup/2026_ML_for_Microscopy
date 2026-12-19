"""Track T: radius per scan through `copilot.learned.tip_map`, in track A's blocks, with the TRUE onset as split.

    conda run -n microhack --no-capture-output python results/track_t/t3_block_radius.py [scans per list]

Blunting and fracture scans. Blocks of 128 lines from the onset (remnant < 64 joins the last). Radius per block, fallback
blocks replaced by the last real one before (or the first after), then non-decreasing and clipped to 2-40 nm (track A's
rule, its message of 2026-12-16). RMSE over the lines after the onset, all scans pooled; in brackets the mean of the per-scan
RMSE. Not the real alarm: no delay, no false or missed alarm.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from copilot.learned import tip_map            # noqa: E402
from copilot.official import datasets          # noqa: E402

RULES = ("lowest", "informed", "median")


def combine(radii):
    """radii: list of (radius, is_fallback) per block."""
    real = [i for i, (_, f) in enumerate(radii) if not f]
    if not real:
        return np.full(len(radii), 18.0)
    v = [radii[max([j for j in real if j <= i], default=real[0])][0] for i in range(len(radii))]
    return np.clip(np.maximum.accumulate(v), 2, 40)


def scan(job):
    lab = datasets.label(*job)
    if lab["degradation_class"] not in (1, 2):
        return None
    s = datasets.generate(lab)
    on, n, px = lab["onset_line"], datasets.N, lab["pixel_size_nm"]
    edges = list(range(on, n, 128)) + [n]
    if len(edges) > 2 and edges[-1] - edges[-2] < 64:
        edges.pop(-2)
    blocks = list(zip(edges[:-1], edges[1:]))
    w = [tip_map.window_maps(s["height_trace"], s["height_retrace"], max(b - 1, 127), px) for _, b in blocks]
    truth = s["tip_radius_per_line"][on:]
    out = {"list": job[0], "cls": lab["degradation_class"], "lines": n - on}
    for rule in RULES:
        c = [tip_map.choose(x, rule) for x in w]
        r = combine([(x["radius"], x["radius"] < tip_map.UNINFORMED_NM) for x in c])
        out[rule] = float(np.mean((np.repeat(r, [b - a for a, b in blocks]) - truth) ** 2))
    out["const18"] = float(np.mean((18.0 - truth) ** 2))
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    res = {}
    with ProcessPoolExecutor(4) as pool:
        for name in ("tune", "tune_sparse"):
            rows = [r for r in pool.map(scan, [(name, i) for i in range(n)], chunksize=5) if r]
            w = np.array([r["lines"] for r in rows])
            res[name] = {"scans": len(rows)}
            for k in ("const18", *RULES):
                e = np.array([r[k] for r in rows])
                pooled = lambda i: np.sqrt((e[i] * w[i]).sum() / w[i].sum())
                c = np.array([r["const18"] for r in rows])
                idx = np.random.default_rng(0).integers(0, len(rows), (2000, len(rows)))
                d = [np.sqrt((e[i] * w[i]).sum() / w[i].sum()) - np.sqrt((c[i] * w[i]).sum() / w[i].sum()) for i in idx]
                res[name][k] = {"rmse": float(pooled(np.arange(len(rows)))), "per_scan_mean": float(np.sqrt(e).mean()),
                                "minus_const_95": [float(v) for v in np.percentile(d, [2.5, 97.5])]}
                print(name, len(rows), k, {a: np.round(b, 2).tolist() for a, b in res[name][k].items()}, flush=True)
    Path(__file__).with_suffix(".json").write_text(json.dumps(res, indent=1))
