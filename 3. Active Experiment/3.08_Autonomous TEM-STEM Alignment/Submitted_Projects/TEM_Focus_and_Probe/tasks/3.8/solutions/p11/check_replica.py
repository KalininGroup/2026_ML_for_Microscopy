import json, time, numpy as np, sys
sys.path.insert(0, "p11"); import ronch_model as rm
img = np.load("p11/ronch_seed3.npy"); rev = json.load(open("p11/ronch_seed3_reveal.json"))
t = time.time(); phi = rm.film(); print("film", time.time() - t, phi.std())
t = time.time(); r = rm.ronch(rm.true_from(rev["hidden"]["mis"], {}), phi); print("ronch", time.time() - t)
print("max abs diff", np.abs(r - img).max(), "rel", np.abs(r - img).max() / img.max(), "corr", np.corrcoef(r.ravel(), img.ravel())[0, 1])
