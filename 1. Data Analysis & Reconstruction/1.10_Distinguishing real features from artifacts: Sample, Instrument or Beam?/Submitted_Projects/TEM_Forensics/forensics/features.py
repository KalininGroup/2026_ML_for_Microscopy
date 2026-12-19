"""Named, physically motivated evidence for one series (or a prefix of it).

Pair evidence comes from TEM Forensics v2 (engine_v2.measure): every frame pair i<j registered near the stage log
and in a wider search, with shot-noise-corrected normalized discrepancy D_ij. Here it is condensed into a short
vector of quantities a microscopist can read.
"""
import sys, json, argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np

import engine_v2 as E  # noqa: E402

SPECIMENS = ["gr", "bio", "au", "si", "sto", "mof"]
NAMES = [
    # detector: things fixed to the camera, one pixel sharp
    "hot_max", "hot_persist", "column_max",
    # stage log: does a larger shift explain the frames better than the logged one?
    "relief_frac", "restored_frac", "wide_shift_A",
    # time course of the residual change
    "adj_med", "first_adj", "rise", "loss_med", "loss_max", "gap", "within", "step_vs_trend",
    # transfer (contrast) change: shot-corrected high-band power and spectral tilt between frames
    "level_maxabs", "level_min", "tilt_maxabs",
    # acquisition context
    "kV", "log_dose", "log_counts", "snr_med",
] + [f"is_{s}" for s in SPECIMENS]


def vector(e, specimen, kV, dose_rate, counts):
    n = e["n"]
    pairs = e["pairs"]
    ij = np.array([(p["i"], p["j"]) for p in pairs])
    loss = np.clip([p["loss"] for p in pairs], -0.1, 1.5)
    wide = np.array([p["wide"] for p in pairs])
    sep = np.array([p["wide_A"] for p in pairs])
    lag = ij[:, 1] - ij[:, 0]
    adj = loss[lag == 1]
    relief = (loss - wide > 0.05) & (sep > 0.5)
    restored = relief & (wide < 0.18)
    split = []
    for k in range(1, n):
        cross = (ij[:, 0] <= k) & (ij[:, 1] > k)
        inside = float(np.median(loss[~cross])) if (~cross).any() else 0.0
        split.append((float(np.median(loss[cross])) - inside, inside))
    gap, within = max(split)
    step_err, trend_err = E.temporal_models(ij, loss, n)
    rise = float(np.median(loss[lag >= max(2, n - 2)]) - np.median(adj)) if n > 2 else 0.0
    level, tilt = np.array(e["level"]), np.array(e["tilt"])
    v = dict(
        hot_max=float(max(e["hot"])), hot_persist=float(e["persistent"]), column_max=float(max(e["column"])),
        relief_frac=float(relief.mean()), restored_frac=float(restored.mean()), wide_shift_A=float(sep.max()),
        adj_med=float(np.median(adj)), first_adj=float(adj[0]), rise=rise, loss_med=float(np.median(loss)),
        loss_max=float(loss.max()), gap=float(gap), within=float(within),
        step_vs_trend=float(np.log((step_err + 1e-3) / (trend_err + 1e-3))),
        level_maxabs=float(np.abs(level).max()), level_min=float(level.min()), tilt_maxabs=float(np.abs(tilt).max()),
        kV=float(kV), log_dose=float(np.log10(dose_rate)), log_counts=float(np.log10(counts)),
        snr_med=float(np.log10(max(np.median([p["snr"] for p in pairs]), 1e-3))),
    )
    for s in SPECIMENS:
        v[f"is_{s}"] = float(specimen == s)
    return [v[k] for k in NAMES]


def one(job):
    root, m, nframes = job
    d = np.load(Path(root) / m["file"])
    f, s = d["frames"][:nframes], d["stage_nm"][:nframes]
    try:
        e = E.measure(f, s, float(m["pixel_A"]))
    except ValueError as err:
        return dict(case=m["case"], n=nframes, rejected=str(err))
    ev = {k: (np.asarray(v).tolist() if not isinstance(v, (int, float, list)) else v) for k, v in e.items()}
    return dict(case=m["case"], n=nframes, x=vector(e, m["specimen"], float(m["kV"]),
                float(m["dose_e_per_A2_per_s"]), float(m["counts_per_px"])), e=ev)


def run(root, metas, prefixes, out, workers=4):
    jobs = [(root, m, n) for m in metas for n in prefixes]
    with Pool(workers) as p:
        res = p.map(one, jobs, chunksize=4)
    res.sort(key=lambda r: (r["case"], r["n"]))
    with open(out, "w") as fo:
        for r in res:
            if "rejected" not in r:
                fo.write(json.dumps(r) + "\n")
    bad = [r for r in res if "rejected" in r]
    if bad:
        with open(str(out) + ".rejected.json", "w") as fo:
            json.dump(bad, fo, indent=1)
        print(f"{len(bad)} series/prefixes rejected, listed in {out}.rejected.json")


if __name__ == "__main__":
    import csv
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--meta", help="jsonl (synthetic) or cases.csv (challenge)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefixes", default="5")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.meta.endswith(".csv"):
        metas = list(csv.DictReader(open(a.meta)))
    else:
        from paths import jsonl
        metas = [json.loads(l) for fn in a.meta.split(",") for l in jsonl(fn)]
    run(a.root, metas, [int(x) for x in a.prefixes.split(",")], a.out, a.workers)
