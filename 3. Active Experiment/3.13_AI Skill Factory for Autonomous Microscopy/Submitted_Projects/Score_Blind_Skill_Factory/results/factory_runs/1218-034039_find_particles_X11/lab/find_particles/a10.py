import json, math, importlib.util, sys
import numpy as np
BASE = "results/factory_runs/1218-034039_find_particles_X11/"
LAB = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk4", BASE + "loop2/find_particles/try1/skill.py")
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)
seed = int(sys.argv[1])
z = np.load(LAB + "h5_seed%d.npz" % seed, allow_pickle=True)
tiles = z["tiles"][:12].astype(float); px = float(z["px"][0])
preps = [sk._prep(t) for t in tiles]
sm = [sk._small(p, t) for p, t in zip(preps, tiles)]
print("seed", seed, "zero-shift NCC of tile0 vs j:", [round(sk._overlap_ncc(sm[0][0], sm[j][0], 0, 0), 3) for j in range(1, len(tiles))])
for j in range(1, len(tiles)):
    row = []
    for i in range(len(tiles)):
        if i == j:
            continue
        cs = sk._shift_candidates(sm[i], sm[j])
        if cs:
            row.append((i, round(cs[0][0], 3), tuple(int(v) for v in cs[0][1]), round(cs[1][0], 3) if len(cs) > 1 else 0))
    row.sort(key=lambda r: -r[1])
    print("tile", j, row[:3])
