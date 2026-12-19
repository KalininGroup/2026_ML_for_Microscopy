import sys, json, time, numpy as np, torch
sys.path.insert(0, "p11"); import ronch_torch as rt
img = np.load("p11/ronch_seed3.npy"); rev = json.load(open("p11/ronch_seed3_reveal.json"))
p0 = rt.mis_vec(rev["hidden"]["mis"])
meas = torch.tensor(img[rt.rm.INSIDE].astype(np.float64))
t = time.time(); r = rt.ronch(torch.tensor(p0)[None]); print("t", time.time() - t, "err", (r[0] - meas).abs().max().item())
t = time.time(); r = rt.ronch(torch.tensor(np.tile(p0, (8, 1)))); print("batch8 t", time.time() - t)
for i, nme in enumerate(rt.NAMES):
    row = []
    for d in [0.1, 0.3, 1, 3, 10, 30, 100]:
        p = p0.copy(); p[i] += d
        row.append(((rt.ronch(torch.tensor(p)[None])[0] - meas) ** 2).mean().item())
    print(nme, " ".join(f"{x:.3f}" for x in row))
print("var", meas.var().item())
