"""gap-particle: which estimator of the particle's center is closest to the truth on the frame the answer is read from?
Saves the final frames (npz) so estimators can be compared offline.

    python scripts/gp_center_exp.py --seeds 801-824 -j 4 --out <dir>
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np


def work(args):
    seeds, cfg, out = args
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from plab import PAGE
    from semhunt.pagesim.page import PageSim
    from semhunt.harness import local_run
    from semhunt.solvers import gap_particle as gp
    stash = []
    orig = gp._measure

    def measure(g, x0, z0, search_um):
        p = orig(g, x0, z0, search_um)
        stash.append((g, p))
        return p
    gp._measure = measure
    rows = []
    with PageSim(PAGE) as sim:
        for seed in seeds:
            stash.clear()
            try:
                r = local_run(sim, "gap-particle", seed, **cfg)
            except Exception as e:
                rows.append({"seed": seed, "fail": str(e)[:60]}); continue
            at = r["truth"]["defects"][0]["at"]
            a = r.get("answer") or {}
            if not stash or "x" not in a:
                rows.append({"seed": seed, "fail": str(r.get("reason"))[:60]}); continue
            g, p = stash[-1]
            np.savez_compressed(Path(out) / f"gp{seed}.npz", img=g.img.astype(np.float32), sx=g.sx, sy=g.sy, pix=g.pix, mag=g.mag,
                                at=np.array(at, float), ans=np.array([a["x"], a["z"]]), d=r.get("d") or 0.0,
                                params=json.dumps({k: v for k, v in (r["truth"].get("params") or {}).items() if isinstance(v, (int, float))}))
            rows.append({"seed": seed, "dx": a["x"] - at[0], "dz": a["z"] - at[2], "d": r.get("d")})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="801-824"); ap.add_argument("-j", type=int, default=4); ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", default="")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    lo, _, hi = a.seeds.partition("-"); seeds = list(range(int(lo), int(hi or lo) + 1))
    cfg = json.loads(a.cfg) if a.cfg else {"dust": 1.0, "astig": [0.2, 0.7]}
    with ProcessPoolExecutor(a.j) as ex:
        rows = [r for part in ex.map(work, [(seeds[i::a.j], cfg, a.out) for i in range(a.j)]) for r in part]
    for r in sorted(rows, key=lambda r: r["seed"]):
        print(r)
