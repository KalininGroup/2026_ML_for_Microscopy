"""Offline: run the try3 _analyse on the saved tiles (no twin) and score against ground truth (development only)."""
import importlib.util
import pickle
import sys

import numpy as np

from ana2 import f1_of, load

LAB = "<repo>/results/factory_runs/1218-054106_find_particles_X20/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-054106_find_particles_X20/loop1/find_particles/try3/skill.py"
spec = importlib.util.spec_from_file_location("sk3", SK)
sk3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sk3)

for seed in [int(s) for s in sys.argv[1:]]:
    d = load(seed)
    z = np.load(LAB + "tiles_seed%d.npz" % seed)
    tiles = []
    for name in sorted(z.files, key=lambda s: int(s.split("_")[0][1:])):
        k, i, j = name[1:].split("_")
        tiles.append(dict(ij=(int(i), int(j)), x=z[name].astype(np.float64)))
    px = d["px"]; n = tiles[0]["x"].shape[0]
    x0, y0 = d["x0y0"]
    lo, hi = d["params"]["size_nm"]
    res = sk3._analyse(tiles, px, n, x0, y0, d["params"]["size_nm"], d["params"]["aspect"], True, 2164.7)
    want = [t for t in d["truth"] if lo <= t["D"] <= hi and d["params"]["aspect"][0] <= t["a"] <= d["params"]["aspect"][1]]
    pos = [(p[0], p[1]) for p in res["positions_nm"]]
    print(seed, f1_of(pos, want), "links", res["links"], "dropped", res["links_dropped"], "resid", round(res["link_residual_px_max"], 2),
          "axis", round(res["axis_angle_deg"], 3), "a_pop", res["rod_aspect_population"], res["notes"])
