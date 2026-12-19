import sys, os, pickle, importlib.util
sys.path.insert(0, os.getcwd())
import numpy as np
R = "results/factory_runs/1218-024634_find_particles_X3/"
spec = importlib.util.spec_from_file_location("t1", R + "loop2/find_particles/try1/skill.py")
t1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t1)
seed = int(sys.argv[1])
d = pickle.load(open(R + "lab/find_particles/t1_seed%d.pkl" % seed, "rb"))
tiles = [(ij, x.astype(np.float64)) for ij, x in d["tiles"]]
print([ij for ij, _ in tiles])
idx = {ij: k for k, (ij, _) in enumerate(tiles)}
for k, (ij, x) in enumerate(tiles):
    i, j = ij
    for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1), (i - 1, j), (i, j - 1)):
        if nb in idx and idx[nb] > k:
            s, pk, ncc = t1._shift(x, tiles[idx[nb]][1])
            print(ij, "->", nb, "shift (px) %.1f %.1f |s|*px %.0f nm  peak %.1f ncc %.2f" % (s[0], s[1], np.hypot(*s) * 2.936, pk, ncc))
