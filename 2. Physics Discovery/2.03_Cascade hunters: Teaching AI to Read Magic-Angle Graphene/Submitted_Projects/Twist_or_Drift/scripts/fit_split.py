"""Run the physics fitter on a split and store per-cascade, per-profile chi^2 (no labels are read here).

    python scripts/fit_split.py --split dev  --out work/fits/dev.json
    python scripts/fit_split.py --split test --out work/fits/test.json
    python scripts/fit_split.py --sims work/sims/hold --out work/fits/hold.json
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse, json, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cascade_hunters as ch
from chid.fit import Fitter

_F = {}


def load_item(item):
    kind, key = item
    if kind == "split":
        split, pid = key
        pe = ch.load_pseudo(pid, split)
        return pid, pe["meta"]["level"], pe["bias"], pe["gate"], pe["didv"]
    z = np.load(key)
    return Path(key).stem, str(z["level"]), z["bias"].astype(float), z["gate"].astype(float), z["didv"].astype(float)


ABL = {"ablation": "none", "prior_level": None}


def init(abl, prior_level):
    ABL.update(ablation=abl, prior_level=prior_level)


def work(item):
    pid, level, bias, gate, didv = load_item(item)
    if level not in _F:
        _F[level] = Fitter(level, ablation=ABL["ablation"], prior_level=ABL["prior_level"])
    t = time.time()
    r = _F[level].run(didv, bias, gate)
    return pid, dict(level=level, chi2=r["chi2"], cfg=r["cfg"], npix=r["npix"], ncol=int(didv.shape[1]),
                     B=r["B"].tolist(), seconds=time.time() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"])
    ap.add_argument("--sims")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ablation", default="none", choices=["none", "no-gate", "no-shift", "no-background"])
    ap.add_argument("--prior-level", default=None, choices=[None, "easy", "medium", "hard"])
    a = ap.parse_args()
    if a.split:
        items = [("split", (a.split, pid)) for pid in ch.pseudo_ids(a.split)]
    else:
        items = [("sim", str(p)) for p in sorted(Path(a.sims, "inputs").glob("*.npz"))]
    if a.limit:
        items = items[: a.limit]
    # group by level so that each worker builds few Fitters
    lv = {}
    for it in items:
        lv.setdefault(load_item(it)[1], []).append(it)
    items = [it for l in sorted(lv) for it in lv[l]]
    t0 = time.time()
    out = {}
    with Pool(a.workers, initializer=init, initargs=(a.ablation, a.prior_level)) as pool:
        for k, (pid, r) in enumerate(pool.imap(work, items, chunksize=4)):
            out[pid] = r
            if (k + 1) % 20 == 0:
                print(f"{k+1}/{len(items)} {time.time()-t0:.0f}s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    print(f"{len(out)} fits -> {a.out} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
