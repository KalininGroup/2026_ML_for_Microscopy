"""Montage: raw frames t and t+1 around Si events (registered -> raw pixel via inverse of to0)."""
import json, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import load, PX
S, F = load(); d = np.load("track.npz", allow_pickle=True); to0 = d["to0"]
def raw(t, x): return ((np.array(x) - to0[t][2]) @ np.linalg.inv(to0[t][:2])) / PX  # (row, col) px
rows = json.load(open("si_events.json")); rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
sel = [r for r in rows if eval(sys.argv[1])]; sel = [sel[i] for i in rng.choice(len(sel), min(8, len(sel)), replace=False)]
fig, ax = plt.subplots(len(sel), 2, figsize=(4.4, 2.2 * len(sel))); H = 25
for k, r in enumerate(sel):
    t = r["t"]
    for m, tt in enumerate([t, t + 1]):
        c = raw(tt, r["x"]).round().astype(int); im = S[tt][max(c[0] - H, 0):c[0] + H, max(c[1] - H, 0):c[1] + H]
        a = ax[k, m]; a.imshow(im, cmap="gray"); a.axis("off"); a.plot(H, H, "r+", ms=8)
        for f in [F[tt]]:
            q = f[(np.abs(f[:, 0] - c[0]) < H) & (np.abs(f[:, 1] - c[1]) < H)]
            a.scatter(q[:, 1] - c[1] + H, q[:, 0] - c[0] + H, c=np.where(q[:, 2] == 1, "yellow", "cyan"), s=4)
        a.set_title(f"t={tt} {r['from_kind']} {r['event'][:22]}" if m == 0 else f"t={tt}", fontsize=6)
plt.tight_layout(); plt.savefig(sys.argv[3] if len(sys.argv) > 3 else "events.png", dpi=110)
