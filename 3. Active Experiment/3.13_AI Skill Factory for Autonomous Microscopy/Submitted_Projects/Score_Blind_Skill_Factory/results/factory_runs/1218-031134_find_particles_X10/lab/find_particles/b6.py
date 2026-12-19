import sys, pickle
import numpy as np
sys.path.insert(0, "<repo>/results/factory_runs/1218-031134_find_particles_X10/lab/find_particles")
from b2 import *
seed = 413
D = pickle.load(open(LAB + "b1_truth_%d.pkl" % seed, "rb"))
img = np.load(LAB + "b1_img_%d.npy" % seed).astype(np.float64)
lo, hi = D["params"]["size_nm"]; amin, amax = D["params"]["aspect"]
for close_nm in (12.0, 15.0):
    os_ = objs(img, D["pix"], close_nm)
    for lf in (0.9, 1.0):
        for sol in (0.0, 0.5, 0.6, 0.7):
            print("close", close_nm, "lo_f", lf, "sol>=", sol, score(os_, D, lo, hi, amin, amax, (lf, 1.15, 0.85, 1.15), lambda o: o["sol"] >= sol), flush=True)
