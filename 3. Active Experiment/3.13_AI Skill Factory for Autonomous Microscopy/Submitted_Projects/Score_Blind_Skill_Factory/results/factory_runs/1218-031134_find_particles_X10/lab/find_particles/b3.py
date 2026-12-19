import sys, pickle
import numpy as np
sys.path.insert(0, "<repo>/results/factory_runs/1218-031134_find_particles_X10/lab/find_particles")
from b2 import *
seed = 413
D = pickle.load(open(LAB + "b1_truth_%d.pkl" % seed, "rb"))
img = np.load(LAB + "b1_img_%d.npy" % seed).astype(np.float64)
lo, hi = D["params"]["size_nm"]; amin, amax = D["params"]["aspect"]
win = (0.9, 1.15, 0.85, 1.15)
for K in (2.0, 2.5):
    for close_nm in (9.0, 12.0, 15.0, 20.0):
        for sm in (0.9, 1.5):
            os_ = objs(img, D["pix"], close_nm, K=K, smooth=sm)
            print("K", K, "close", close_nm, "smooth", sm, "n", len(os_), "base", score(os_, D, lo, hi, amin, amax, win, lambda o: True),
                  "sol>=.8", score(os_, D, lo, hi, amin, amax, win, lambda o: o["sol"] >= 0.8),
                  "lo-lim .8", score(os_, D, lo, hi, amin, amax, (0.8, 1.15, 0.85, 1.15), lambda o: o["sol"] >= 0.8), flush=True)
