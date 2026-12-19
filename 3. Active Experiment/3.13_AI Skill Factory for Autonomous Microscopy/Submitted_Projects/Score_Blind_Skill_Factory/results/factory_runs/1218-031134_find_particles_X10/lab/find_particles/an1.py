import pickle, sys, importlib.util
import numpy as np
import imageio.v3 as iio
ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "exp3_seed%d.pkl" % seed, "rb"))
rec = d["rec"]
for i, r in enumerate(rec):
    print(i, r["n"], r["t"], round(r["pix"], 3), np.round(r["stage"], 1), "mean %.0f std/mean %.4f" % (r["data"].mean(), r["data"].std() / r["data"].mean()))
x0 = d["truth"]["centre_nm"]
print("start stage", x0, "offset", d["truth"]["offset_nm"])
print({k: v for k, v in d["out"].items() if k != "positions_nm"})


def save(a, name):
    lo, hi = np.percentile(a, [0.5, 99.5])
    iio.imwrite(LAB + name, (np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8))


idx = [i for i, r in enumerate(rec) if r["n"] == 1024]
if idx:
    i = idx[len(idx) // 2]
    save(rec[i]["data"], "an1_s%d_tile%d.png" % (seed, i))
    print("saved tile", i)
