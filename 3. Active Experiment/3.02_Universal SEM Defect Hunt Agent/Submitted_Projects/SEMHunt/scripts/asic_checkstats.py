"""Statistics of the track-crack high-magnification checks, for the real break and for everything else.

usage: asic_checkstats.py --seeds A-B --cfg '{...}' --decoys KINDS
Runs the solver with frames saved (scripts/asic_eval.py), then reads every 'candidate check' of each run's trace and
labels it real (within 0.6 um of the truth) or not.
"""
import sys, os, json, glob, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import asic_eval as E

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", default="1-8"); ap.add_argument("-j", type=int, default=2)
    ap.add_argument("--cfg", default="{}"); ap.add_argument("--decoys", default="")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-"); seeds = list(range(int(lo), int(hi or lo) + 1))
    kinds = [k for k in a.decoys.split(",") if k]
    from concurrent.futures import ProcessPoolExecutor
    chunks = [seeds[i::a.j] for i in range(a.j) if seeds[i::a.j]]
    with ProcessPoolExecutor(len(chunks)) as ex:
        rows = sorted(sum(ex.map(E.work, [("track-crack", c, json.loads(a.cfg), kinds, True) for c in chunks]), []), key=lambda r: r["seed"])
    keys = ("score", "length", "depth_full", "nb", "sp_dev", "edge_dev", "edge_min")
    real, other = [], []
    for r in rows:
        d = sorted(glob.glob(f"{E.SAVE_ROOT}/*-local{r['seed']}-track-crack"))[-1]
        tx, _, tz = r["truth"]
        for line in open(f"{d}/trace.jsonl"):
            ev = json.loads(line)
            if ev.get("message") != "candidate check":
                continue
            g = ev["data"]
            if "x" not in g:
                continue
            is_real = np.hypot(g["x"] - tx, g["z"] - tz) < 0.6
            rec = dict(seed=r["seed"], score=g["survey"]["score"], length=g.get("length"), depth_full=g.get("depth_full"),
                       nb=max(g.get("nb") or [0]), sp_dev=g.get("sp_dev"), edge_dev=g.get("edge_dev", float("nan")),
                       edge_min=min(g.get("edge_devs") or [float("nan")]), why=g.get("why"))
            (real if is_real else other).append(rec)
        print(f"{'OK ' if r['correct'] else 'BAD'} seed {r['seed']} {r['reason']} err {r['error'] and r['error'] * 1e6}")
    for name, L in (("REAL", real), ("OTHER", other)):
        print(f"== {name}: {len(L)} checks")
        for rec in (L if os.environ.get("ALL") or name == "OTHER" else []):
            print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()})
        if L:
            for k in keys:
                v = np.array([rec[k] for rec in L if rec[k] is not None], float)
                print(f"   {k}: min {np.nanmin(v):.3f} median {np.nanmedian(v):.3f} max {np.nanmax(v):.3f}")
