"""offline harness: run _analyse of a skill file on saved tiles (278 / 482) and score against saved truth."""
import importlib.util, pickle, sys, math, time
import numpy as np
LAB = "<repo>/results/factory_runs/1218-044658_find_particles_X15/lab/find_particles/"


def load(path):
    spec = importlib.util.spec_from_file_location("skx", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score(pk, pos):
    lo, hi = pk["params"]["size_nm"]; alo, ahi = pk["params"]["aspect"]
    ps = [p for p in pk["particles"] if lo <= p["D"] <= hi and alo <= p["a"] <= ahi]
    used, tp = set(), 0
    for x, y in pos:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x"] - x, p["y"] - y) <= 0.5 * p["D"] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(pos) if pos else 0
    rec = tp / len(ps)
    return tp, len(pos), len(ps), round((2 * prec * rec / (prec + rec) if prec + rec else 0), 3)


def run(path, seeds=(278, 482), step_nm=2164.7):
    mod = load(path)
    out = {}
    for seed in seeds:
        pk = pickle.load(open(LAB + "exp1_%d.pkl" % seed, "rb"))
        z = np.load(LAB + "tiles_%d.npz" % seed)
        tiles = [dict(ij=ij, x=z["t%d" % k].astype(np.float64)) for k, ij in enumerate(pk["ij"])]
        px = pk["px"]; x0, y0 = pk["x0y0"]
        n = tiles[0]["x"].shape[0]
        t = time.time()
        res = mod._analyse(tiles, px, n, x0, y0, pk["params"]["size_nm"], pk["params"]["aspect"], pk["info"].get("tile_step_nm", step_nm), True)
        pos = [(p[0] - 0.0, p[1]) for p in res["positions_nm"]]
        pos = [(p[0] * 1.0, p[1] * 1.0) for p in pos]
        out[seed] = (score(pk, pos), round(time.time() - t, 1), res)
    return out


if __name__ == "__main__":
    path = sys.argv[1]
    o = run(path)
    for s, (sc, dt, res) in o.items():
        print(s, "tp/found/true/f1", sc, "t", dt, res.get("tilt_rescue"))
