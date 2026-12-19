"""Signed answer errors (dx, dz in um) of an asic solver over seeds: separates a systematic offset from scatter.
usage: asic_bias.py TASK --seeds A-B -j 2 --cfg '{...}'"""
import sys, os, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import asic_eval as E

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("task"); ap.add_argument("--seeds", default="1-8")
    ap.add_argument("-j", type=int, default=2); ap.add_argument("--cfg", default="{}")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-"); seeds = list(range(int(lo), int(hi or lo) + 1))
    from concurrent.futures import ProcessPoolExecutor
    chunks = [seeds[i::a.j] for i in range(a.j) if seeds[i::a.j]]
    with ProcessPoolExecutor(len(chunks)) as ex:
        rows = sorted(sum(ex.map(E.work, [(a.task, c, json.loads(a.cfg), [], False) for c in chunks]), []), key=lambda r: r["seed"])
    d = []
    for r in rows:
        if not r.get("ans"):
            continue
        dx = float(r["ans"]["x"]) - r["truth"][0]                 # the solver's answer: specimen x, z [um]
        dz = float(r["ans"]["z"]) - r["truth"][2]
        d.append((dx, dz))
        print(f"seed {r['seed']:4d} {'OK ' if r['correct'] else 'BAD'} dx {dx:+.4f} dz {dz:+.4f} err {np.hypot(dx, dz):.4f}")
    d = np.array(d)
    print(f"mean dx {d[:, 0].mean():+.4f} sd {d[:, 0].std():.4f} | mean dz {d[:, 1].mean():+.4f} sd {d[:, 1].std():.4f} | "
          f"median err {np.median(np.hypot(d[:, 0], d[:, 1])):.4f} mean err {np.mean(np.hypot(d[:, 0], d[:, 1])):.4f}")
