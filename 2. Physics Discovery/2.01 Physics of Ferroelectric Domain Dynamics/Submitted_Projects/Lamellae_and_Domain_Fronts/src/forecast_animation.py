"""Animation: measurement next to forecast."""

import pickle, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

d = pickle.load(open("final.pkl", "rb"))
S = d["S"]
s0 = d["s0"]
t = d["t"]
V = d["V"]
um = (10 / 256) ** 2
B = np.zeros_like(s0)
B[6:-6, 6:-6] = 1
H = d["H"]
h = (H - np.percentile(H, 2)) / (np.percentile(H, 98) - np.percentile(H, 2))
h = np.clip(h, 0, 1) * 0.35 + 0.1
rmse = lambda a: np.sqrt(np.mean((a - d["At"]) ** 2))
print("area RMSE law %.2f persistence %.2f" % (rmse(d["Ap"]), rmse(np.full(19, (s0 & B).sum() * um))))


def img(old):
    im = np.dstack([h] * 3)
    o = old & B
    im[s0 & B & ~old] = [0.93, 0.63, 0]
    im[o] = [0.25, 0.6, 0.95]
    return im


F, a = plt.subplots(1, 2, figsize=(10, 5.9))
F.patch.set_facecolor("#111")
ims = []
for x, n in zip(a, ("Microscope", "Model (has only seen frames 0–19)")):
    ims.append(x.imshow(img(s0), origin="lower", extent=[0, 9.6, 0, 9.6]))
    x.set_title(n, color="w", fontsize=13)
    x.axis("off")
tx = F.text(0.5, 0.045, "", color="w", ha="center", fontsize=12)
F.text(
    0.5,
    0.95,
    "Blue: original domain still there     Amber: switched since frame 19",
    color="#ccc",
    ha="center",
    fontsize=11,
)
F.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.1, wspace=0.04)


def up(k):
    k = min(k, 21) - 3
    old = s0 if k < 0 else d["tru"][k] & s0
    pr = s0 if k < 0 else s0 & ~d["masks"][k]
    i = 19 if k < 0 else 20 + k
    ims[0].set_data(img(old))
    ims[1].set_data(img(pr))
    tx.set_text(f"Frame {i}   {V[i]:+.1f} V   {t[i]:.0f} min")
    return ims


FuncAnimation(F, up, frames=28).save("prediccion_vs_real.gif", writer=PillowWriter(fps=4), dpi=85)
up(21)
F.savefig("last.png", dpi=85)
