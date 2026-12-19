"""Offline sanity check of try3 on a stored tile (no twin): both detector paths run, the default path equals try2."""
import importlib.util, numpy as np, time
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
B = "results/factory_runs/1218-025215_find_particles_X7/loop3/find_particles/"
def load(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
m3 = load(B + "try3/skill.py", "t3"); m2 = load(B + "try2/skill.py", "t2")
img = np.load(LAB + "exp61_s7_tiles.npy")[0].astype(float)
t0 = time.time()
d2, s2, n2 = m2._detect(img, 3.96855763, 20.0, 60.0)
d3, s3, n3 = m3._detect(img, 3.96855763, 20.0, 60.0, False)
d3e, s3e, n3e = m3._detect(img, 3.96855763, 20.0, 60.0, True)
print("time %.1f" % (time.time() - t0))
print("try2 dets", len(d2), "try3 default dets", len(d3), "identical eq:", all(abs(a["eq"] - b["eq"]) < 1e-9 for a, b in zip(d2, d3)))
print("extent path dets", len(d3e), "weak", sum(d["weak"] for d in d3e))
print("USE_EXTENT_SIZE", m3.USE_EXTENT_SIZE)
