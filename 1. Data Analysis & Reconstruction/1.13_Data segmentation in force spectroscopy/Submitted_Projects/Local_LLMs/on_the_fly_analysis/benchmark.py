"""Test every method on whole scans, on unfinished scans and on images with a known answer.

    python benchmark.py results scan1.nhf scan2.nhf ... [--labels lamella_labels.json]

Writes six tables into the results folder. Takes roughly 20 minutes for eight scans on a laptop.
    phases.csv        per scan and method: forward/backward agreement, agreement with the majority of the other methods, area
    fibres.csv        per scan and method: area, forward/backward overlap corrected for chance
    unfinished.csv    the same methods on the first 10, 20, 30, 50 and 75% of the lines
    known_answer.csv  accuracy on simulated images (see phantom.py)
    hand_labels.csv   fibre methods against hand-labelled patches
    settling.csv      where the live analysis says "settled", and how far the answer is then from the full scan
"""
import argparse
import base64
import json
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score as ari

import live
import phantom
from methods import Context
from pipelines import FIBRE
from wavemode import Scan, load_maps, part

warnings.filterwarnings("ignore")
PARTS = (.1, .2, .3, .5, .75)
CASES = {                                       # name: (which real scan supplies numbers and noise, what is drawn)
    "A: 1 material": ("new", dict(materials=1)),
    "A: 2 materials": ("new", dict(materials=2)),
    "A: 3 materials": ("new", dict(materials=3)),
    "B: 2 materials": ("old", dict(materials=2, cover=.06, radius=(7, 14))),
    "B: 2 materials + fibres": ("old", dict(materials=2, cover=.06, radius=(7, 14), fibres=.25)),
    "B: 1 material + fibres": ("old", dict(materials=1, fibres=.25)),
}


def everything(maps, dx, dy, use=live.ALL):
    c, out = Context(maps, dx, dy), {}
    for n in use:
        t = time.perf_counter()
        r = live.run(n, maps, dx, dy, c)
        out[n] = dict(labels=r["labels"], materials=r["materials"], fibre_area=r.get("fibre_area"), seconds=time.perf_counter() - t)
    return out


def one_scan(job):
    path, cache = job
    s = Scan(path)
    dx, dy = s.width / s.nx, s.height / s.ny
    m = {d: load_maps(path, d, cache) for d in ("Forward", "Backward")}
    out = {("Forward", 1.): everything(m["Forward"], dx, dy), ("Backward", 1.): everything(m["Backward"], dx, dy)}
    for p in PARTS:
        out["Forward", p] = everything(part(m["Forward"], round(p * s.ny)), dx, dy)
    return Path(path).stem, out


def one_phantom(job):
    case, seed, maps, labels, dx, dy = job
    fwd, bwd, truth, fibre = phantom.make(maps, labels, seed=seed, **CASES[case][1])
    a, b = everything(fwd, dx, dy), everything(bwd, dx, dy)
    rows = []
    for n, r in a.items():
        lab, found = live.phase_only(r["labels"]), r["labels"] == FIBRE
        row = dict(case=case, seed=seed, method=n)
        if r["materials"]:
            k = min(r["materials"], b[n]["materials"])
            row.update(found_materials=k, true_materials=CASES[case][1]["materials"], ARI_truth=ari(truth.ravel(), lab.ravel()))
        if r["fibre_area"] is not None:
            row.update(fibre_F1=2 * (found & fibre).sum() / max(found.sum() + fibre.sum(), 1) if fibre.any() else np.nan, fibre_area_pct=100 * r["fibre_area"])
        rows.append(row)
    return rows


def settling(job):
    """Live run on stored maps: at which line does it say "settled", and how good is the answer then?"""
    path, cache = job
    s = Scan(path)
    L = live.LiveScan(s, ["Quick"])
    L.maps = {d: load_maps(path, d, cache) for d in ("Forward", "Backward")}
    for n in [*range(L.first, s.ny, L.every), s.ny]:
        L.lines = dict(Forward=n, Backward=n)
        L.update(n)
    stop, end = next((u for u in L.history if u["settled"]), L.history[-1]), L.history[-1]
    pick = lambda u: dict(materials=u["materials"]["Quick"], domains=u["domain_area"]["Quick"], fibres=u["fibre_area"]["Quick"], network=L.verdict(u, "Quick").startswith("network"))
    return dict(scan=Path(path).stem, settled_at_line=stop["lines"], share_of_scan=stop["lines"] / s.ny, **{f"{k}_then": v for k, v in pick(stop).items()}, **{f"{k}_full_scan": v for k, v in pick(end).items()})


def read_labels(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    n = d["size"]
    return [(p["scan"], np.s_[p["row"]:p["row"] + n, p["col"]:p["col"] + n], np.frombuffer(base64.b64decode(p["labels"]), np.uint8).reshape(n, n)[::-1]) for p in d["patches"] if p["done"]]


def main(out, scans, labels=None, seeds=(11, 12, 13), workers=4, cache=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache = cache or out / "cache"
    with ProcessPoolExecutor(workers) as pool:
        R = dict(pool.map(one_scan, [(str(p), str(cache)) for p in scans]))
        with open(Path(cache) / "all_labels.pkl", "wb") as f:
            pickle.dump(R, f)
        pd.DataFrame(pool.map(settling, [(str(p), str(cache)) for p in scans])).to_csv(out / "settling.csv", index=False, float_format="%.4g")
        P, F, U, H = [], [], [], []
        for name, r in R.items():
            full, back = r["Forward", 1.], r["Backward", 1.]
            votes = {n: live.phase_only(full[n]["labels"]) > 0 for n in live.PHASES if not n.startswith("8")}          # HDBSCAN may return 1 class
            for n, v in full.items():
                a, b = v["labels"], back[n]["labels"]
                if v["materials"]:
                    ref = np.mean([x for q, x in votes.items() if q != n], 0) > .5
                    P.append(dict(scan=name, method=n, forward_backward_ARI=ari(live.phase_only(a).ravel(), live.phase_only(b).ravel()), majority_ARI=ari(ref.ravel(), live.phase_only(a).ravel()),
                                  domain_area_pct=100 * (live.phase_only(a) > 0).mean(), materials=min(v["materials"], back[n]["materials"]), seconds=v["seconds"]))
                if v["fibre_area"] is not None:
                    F.append(dict(scan=name, method=n, area_pct_of_matrix=100 * v["fibre_area"], forward_backward_overlap=live.overlap(a == FIBRE, b == FIBRE), seconds=v["seconds"]))
                for p in PARTS:
                    w = r["Forward", p][n]
                    x, y = w["labels"], a[:len(w["labels"])]
                    row = dict(scan=name, method=n, share_of_lines=p, seconds=w["seconds"], materials=w["materials"])
                    if v["materials"]:
                        row.update(same_as_final_ARI=ari(live.phase_only(x).ravel(), live.phase_only(y).ravel()), majority_ARI=ari(ref[:len(x)].ravel(), live.phase_only(x).ravel()))
                    if v["fibre_area"] is not None:
                        row.update(fibre_area=100 * w["fibre_area"], fibre_same_as_final=2 * ((x == FIBRE) & (y == FIBRE)).sum() / max((x == FIBRE).sum() + (y == FIBRE).sum(), 1))
                    U.append(row)
        pd.DataFrame(P).to_csv(out / "phases.csv", index=False, float_format="%.4g")
        pd.DataFrame(F).to_csv(out / "fibres.csv", index=False, float_format="%.4g")
        pd.DataFrame(U).to_csv(out / "unfinished.csv", index=False, float_format="%.4g")

        if labels:
            patches = [p for p in read_labels(labels) if p[0] in R]
            for n in [*live.PIPELINES, *live.FIBRES]:
                tp = fp = fn = 0
                clean = []
                for scan, box, lab in patches:
                    # score only pixels labelled matrix or fibre and not masked as a domain edge by the Joint pipeline
                    ok, y = (lab < 2) & (R[scan]["Forward", 1.]["Joint"]["labels"][box] != 8) & (R[scan]["Forward", 1.]["Joint"]["labels"][box] != 1), lab == 1
                    m = R[scan]["Forward", 1.][n]["labels"][box] == FIBRE
                    if (y & ok).any():
                        tp, fp, fn = tp + (m & y & ok).sum(), fp + (m & ~y & ok).sum(), fn + (~m & y & ok).sum()
                    else:
                        clean.append(100 * m[ok].mean())
                H.append(dict(method=n, precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), F1=2 * tp / max(2 * tp + fp + fn, 1), false_area_pct_where_no_fibres=np.mean(clean)))
            pd.DataFrame(H).to_csv(out / "hand_labels.csv", index=False, float_format="%.3g")

        source = {"new": next((p for p in scans if "Mode_Probe" in str(p)), scans[0]), "old": next((p for p in scans if "106.0deg_2026-02-23_09" in str(p)), scans[-1])}
        jobs = []
        for case, (which, _) in CASES.items():
            s, name = Scan(source[which]), Path(source[which]).stem
            m = load_maps(source[which], "Forward", cache)
            jobs += [(case, i, m, (R[name]["Forward", 1.]["7 Ward"]["labels"] > 0).astype(int), s.width / s.nx, s.height / s.ny) for i in seeds]
        K = sum(pool.map(one_phantom, jobs), [])
        pd.DataFrame(K).to_csv(out / "known_answer.csv", index=False, float_format="%.4g")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out")
    a.add_argument("scans", nargs="+")
    a.add_argument("--labels")
    a.add_argument("--cache")
    a.add_argument("--workers", type=int, default=4)
    a = a.parse_args()
    t = time.time()
    main(a.out, a.scans, a.labels, workers=a.workers, cache=a.cache)
    print(f"done in {(time.time() - t) / 60:.1f} min", file=sys.stderr)
