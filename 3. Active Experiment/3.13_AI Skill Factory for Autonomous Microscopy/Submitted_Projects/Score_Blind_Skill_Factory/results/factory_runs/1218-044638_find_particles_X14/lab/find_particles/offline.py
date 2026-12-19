"""Offline detector variants on saved tiles (no twin). usage: offline.py <skill.py> <variant,...> <seed,...>"""
import importlib.util
import json
import math
import sys
from multiprocessing import Pool

import numpy as np

LAB = "<repo>/results/factory_runs/1218-044638_find_particles_X14/lab/find_particles/"


def load(path):
    spec = importlib.util.spec_from_file_location("skx", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score(truth, params, pos):
    lo, hi = params["size_nm"]; alo, ahi = params["aspect"]
    ps = [p for p in truth if lo <= p["D"] <= hi and alo <= p["a"] <= ahi]
    used, tp = set(), 0
    for x, y in pos:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x"] - x, p["y"] - y) <= 0.5 * p["D"] + 5:
                used.add(i); tp += 1
                break
    P = tp / len(pos) if pos else 0.0
    R = tp / len(ps) if ps else 1.0
    f1 = 2 * P * R / (P + R) if P + R else 0.0
    return len(ps), len(pos), tp, f1


def work(args):
    skill, variants, seed = args
    mod = load(skill)
    meta = json.load(open(LAB + "meta_seed%d.json" % seed))
    z = np.load(LAB + "tiles_seed%d.npz" % seed)
    tiles = [dict(ij=tuple(int(v) for v in ij), x=z["tiles"][k].astype(np.float64)) for k, ij in enumerate(z["ij"])]
    cache = {}
    orig_shift = mod._shift

    def shift_c(a, b):
        key = (id(a), id(b))
        if key not in cache:
            cache[key] = orig_shift(a, b)
        return cache[key]
    mod._shift = shift_c
    out = []
    for v in variants:
        cfg = {}
        for kv in v.split("+"):
            if "=" in kv:
                k, val = kv.split("=")
                cfg[k] = float(val)
        for k, val in cfg.items():
            setattr(mod, k, val)
        if not hasattr(mod, "_orig_outline"):
            mod._orig_outline = mod._detect_outline
        if "OUTLINE_K" in cfg or "OUTLINE_CLOSE_NM" in cfg:
            kk = cfg.get("OUTLINE_K", 2.0); cc = cfg.get("OUTLINE_CLOSE_NM", 12.0)
            mod._detect_outline = (lambda x, px, lo, _k=kk, _c=cc: mod._orig_outline(x, px, lo, k=_k, close_nm=_c))
        res =mod._analyse(tiles, meta["px"], tiles[0]["x"].shape[0], meta["x0y0"][0], meta["x0y0"][1],
                           meta["params"]["size_nm"], meta["params"]["aspect"], False)
        pos = [(p[0] - meta["x0y0"][0] * 1e9, p[1] - meta["x0y0"][1] * 1e9) for p in res["positions_nm"]]
        # the skill returns x0*1e9 + v: truth is in the same frame as returned values (stage nm, skill frame)
        pos2 = [(p[0], p[1]) for p in res["positions_nm"]]
        out.append((seed, v, score(meta["truth"], meta["params"], pos2), res.get("detector")))
    return out


if __name__ == "__main__":
    skill = sys.argv[1]
    variants = sys.argv[2].split(",")
    seeds = [int(s) for s in sys.argv[3].split(",")]
    with Pool(len(seeds)) as pool:
        rs = pool.map(work, [(skill, variants, s) for s in seeds])
    for r in rs:
        for seed, v, (nt, nf, tp, f1), det in r:
            print("seed %d %-40s true %d found %d matched %d P %.2f R %.2f F1 %.3f  [%s]" % (
                seed, v, nt, nf, tp, tp / max(nf, 1), tp / max(nt, 1), f1, det))
