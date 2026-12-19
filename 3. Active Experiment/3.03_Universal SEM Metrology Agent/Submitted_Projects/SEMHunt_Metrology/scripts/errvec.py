"""Error vectors of a locate task on the local page: answer minus truth [um], per seed, and their mean (a bias can be
taken out; scatter cannot).

    python scripts/errvec.py <task> --seeds 1-16 [-j 4] [--cfg '{...}']
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np


def work(args):
    key, seeds, cfg = args
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from plab import PAGE
    from semhunt.pagesim.page import PageSim
    from semhunt.harness import local_run
    rows = []
    with PageSim(PAGE) as sim:
        for seed in seeds:
            try:
                r = local_run(sim, key, seed, **cfg)
            except Exception as e:
                rows.append({"seed": seed, "fail": f"{type(e).__name__}: {str(e)[:60]}"}); continue
            a = r.get("answer") or {}
            d = (r["truth"].get("defects") or [{}])[0]
            at = d.get("at")
            if "x" not in a or at is None:
                rows.append({"seed": seed, "fail": str(r.get("reason"))[:60]}); continue
            pl = r.get("plain") or (a["x"], a["z"])
            rows.append({"seed": seed, "dx": a["x"] - at[0], "dz": a["z"] - at[2], "px": pl[0] - at[0], "pz": pl[1] - at[2], "ok": bool(r.get("correct")), "truth": d,
                         "controls": {k: r.get("final_controls", {}).get(k) for k in ("stigX", "stigY", "mag")}})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task"); ap.add_argument("--seeds", default="1-16"); ap.add_argument("-j", type=int, default=4); ap.add_argument("--cfg", default="")
    a = ap.parse_args()
    if "," in a.seeds:
        seeds = [int(q) for q in a.seeds.split(",")]
    else:
        lo, _, hi = a.seeds.partition("-"); seeds = list(range(int(lo), int(hi or lo) + 1))
    cfg = json.loads(a.cfg) if a.cfg else {"dust": 1.0, "astig": [0.2, 0.7]}
    with ProcessPoolExecutor(a.j) as ex:
        rows = [r for part in ex.map(work, [(a.task, seeds[i::a.j], cfg) for i in range(a.j)]) for r in part]
    rows.sort(key=lambda r: r["seed"])
    good = [r for r in rows if "dx" in r]
    for r in rows:
        if "dx" in r:
            t = r["truth"]
            print("seed %4d  dx %+8.4f dz %+8.4f  |e| %.4f  %s  truth %s" % (r["seed"], r["dx"], r["dz"], np.hypot(r["dx"], r["dz"]), "ok " if r["ok"] else "BAD",
                  {k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items() if k not in ("at", "type", "id")}))
        else:
            print("seed %4d  %s" % (r["seed"], r["fail"]))
    if good:
        e = np.array([[r["dx"], r["dz"]] for r in good])
        pe = np.array([[r["px"], r["pz"]] for r in good])
        print("plain answer (before any correction the solver made): mean dx %+.4f dz %+.4f  std %.4f %.4f  mean |e| %.4f  |  as sent: mean |e| %.4f" % (
            pe[:, 0].mean(), pe[:, 1].mean(), pe[:, 0].std(), pe[:, 1].std(), np.hypot(*pe.T).mean(), np.hypot(*e.T).mean()))
        print("n %d  mean dx %+.4f dz %+.4f  std %.4f %.4f  median |e| %.4f  after removing the mean: %.4f" % (
            len(e), e[:, 0].mean(), e[:, 1].mean(), e[:, 0].std(), e[:, 1].std(), np.median(np.hypot(*e.T)), np.median(np.hypot(*(e - e.mean(0)).T))))
