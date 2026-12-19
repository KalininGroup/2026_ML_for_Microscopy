"""g6: apply try2._place_tiles to the logged pair shifts of the g4 runs (277, 141, 172)."""
import pickle, importlib.util
import numpy as np

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s2", "results/factory_runs/1218-024554_find_particles_X1/loop3/find_particles/try2/skill.py")
s2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2)
grid = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
idx = {g: k for k, g in enumerate(grid)}
pairs = []
for k, (i, j) in enumerate(grid):
    for nb in ((i + 1, j), (i, j + 1), (i + 1, j + 1), (i + 1, j - 1)):
        if nb in idx:
            pairs.append((k, idx[nb]))
for seed in (277, 141, 172):
    D = pickle.load(open(LAB + "g4_%d.pkl" % seed, "rb"))
    eqs = [(k, l, -np.array(s), ncc) for (k, l), (s, pk, ncc) in zip(pairs, D["log"])]
    off, linked, dropped, rms = s2._place_tiles(9, eqs)
    print(seed, "linked", len(linked), "dropped", dropped, "rms px %.2f" % rms, "F1 of that run", round(D["check"]["f1"], 3))
    print("   origins", np.round(off, 1).tolist())
