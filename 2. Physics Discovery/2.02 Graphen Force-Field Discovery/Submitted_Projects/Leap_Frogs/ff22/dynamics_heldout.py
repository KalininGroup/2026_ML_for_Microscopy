"""A4: held-out test of the Si dynamics. Rates and class transitions are estimated on frame pairs 0-23 (t -> t+1)
and used to predict frame pairs 24-48. Same events and labels as si_refine.py (refined Si blob, local registration,
displacement to the nearest Si in the next frame; class by atoms within 2.0 Å: edge ≤ 2, 3f = 3 embedded, 4f+ ≥ 4).
Outcome of a Si at t: "stay" (d ≤ 1.1 Å), "jump" (1.1-2.9 Å), "lost" (> 2.9 Å, no Si there in t+1); for stay/jump also
the class of the matched Si in t+1. Bands: block bootstrap (blocks of 4 frames) of the training half, plus the binomial
spread of the test half. Also the per-frame class populations vs time (stationarity). -> dynamics_heldout.json/.png"""
import json, numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from si_refine_lib import fit_blob, local_shift
from common import load, PX
S, F = load(); d = np.load("track.npz", allow_pickle=True); R, cls, to0 = d["R"], d["cls"], d["to0"]
trees = [cKDTree(r) for r in R]; NT = len(F); SPLIT = 24
lab = lambda cn, ctx: "edge" if cn <= 2 else (("3f" if ctx >= 10 else "3f_open") if cn == 3 else "4f+")
SI = []
for t in range(NT):
    img = gaussian_filter(S[t], 0.7); pos = []
    for i in np.where(cls[t] == 1)[0]:
        res = fit_blob(img, F[t][i, :2])
        if res is None or res[0] is None: continue
        x = np.r_[res[0] * PX, 1] @ to0[t]
        cn = len(trees[t].query_ball_point(R[t][i], 2.0)) - 1; ctx = len(trees[t].query_ball_point(R[t][i], 3.2))
        pos.append((x[0], x[1], lab(cn, ctx)))
    SI.append(pos)
EV = []  # (t, class, outcome, class_next)
for t in range(NT - 1):
    if not SI[t + 1]: continue
    nxt = np.array([p[:2] for p in SI[t + 1]]); tb = cKDTree(nxt)
    for x, y, c in SI[t]:
        sh = local_shift(R, cls, trees, t, np.array([x, y]), 8.0)
        if sh is None or len(trees[t + 1].query_ball_point(np.array([x, y]) + sh, 3.2)) < 6: continue
        dd, j = tb.query(np.array([x, y]) + sh)
        o = "stay" if dd <= 1.1 else ("jump" if dd <= 2.9 else "lost")
        EV.append((t, c, o, SI[t + 1][j][2] if o != "lost" else None))
json.dump(dict(events=EV, si=[[p[2] for p in pos] for pos in SI]), open("dynamics_events.json", "w"))  # for markov_forecast.py
C = ["3f", "edge", "4f+"]; O = ["stay", "jump", "lost"]
def rates(ev):
    out = {}
    for c in C:
        e = [x for x in ev if x[1] == c]; n = len(e)
        out[c] = dict(n=n, **{o: (sum(x[2] == o for x in e) / n if n else np.nan) for o in O},
                      **{f"to_{c2}": (sum(x[3] == c2 for x in e if x[2] != "lost") / max(1, sum(x[2] != "lost" for x in e))) for c2 in C})
    return out
A = [e for e in EV if e[0] < SPLIT]; B = [e for e in EV if e[0] >= SPLIT]
rA, rB = rates(A), rates(B); rng = np.random.default_rng(0)
blocks = sorted({e[0] // 4 for e in A})
boot = [rates([e for b in rng.choice(blocks, len(blocks)) for e in A if e[0] // 4 == b]) for _ in range(500)]
out = dict(split=SPLIT, train=rA, test=rB, checks={})
print(f"train: frame pairs 0-{SPLIT - 1} ({len(A)} Si-frames); test: {SPLIT}-{NT - 2} ({len(B)} Si-frames)")
print("class  quantity      train p   test: n  observed  predicted [90 % band]   inside")
for c in C:
    for q in O[1:] + [f"to_{c2}" for c2 in C if c2 != c]:
        nB = rB[c]["n"] if not q.startswith("to_") else sum(1 for e in B if e[1] == c and e[2] != "lost")
        obs = sum(1 for e in B if e[1] == c and (e[2] == q if q in O else (e[2] != "lost" and e[3] == q[3:])))
        pb = np.array([b[c][q] for b in boot]); pb = pb[np.isfinite(pb)]
        sim = rng.binomial(nB, np.clip(rng.choice(pb, 4000), 0, 1))
        lo, hi = np.percentile(sim, [5, 95]); pred = nB * rA[c][q]
        ok = bool(lo <= obs <= hi); out["checks"][f"{c} {q}"] = dict(n=nB, obs=int(obs), pred=float(pred), band=[float(lo), float(hi)], inside=ok)
        print(f"{c:5s}  {q:12s}  {rA[c][q]:.3f}   {nB:4d}   {obs:4d}     {pred:6.1f} [{lo:.0f}, {hi:.0f}]       {'yes' if ok else 'NO'}")
pop = {c: [sum(p[2] == c for p in SI[t]) for t in range(NT)] for c in C + ["3f_open"]}
tot = np.array([len(SI[t]) for t in range(NT)])
for c in C:
    f = np.array(pop[c]) / np.maximum(tot, 1); sl = np.polyfit(np.arange(NT), f, 1)[0]
    out.setdefault("pop_trend_per_10_frames", {})[c] = float(10 * sl)
    print(f"population fraction {c:5s}: frames 0-9 {f[:10].mean():.2f}, 40-49 {f[-10:].mean():.2f}, trend {10 * sl:+.3f} per 10 frames")
out["population"] = pop; out["total"] = tot.tolist()
n_in = sum(v["inside"] for v in out["checks"].values()); print(f"{n_in} of {len(out['checks'])} held-out quantities inside the 90 % band")
json.dump(out, open("dynamics_heldout.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6.4, 3.6)); col = {"3f": "#257de0", "edge": "#f47230", "4f+": "#00b894"}
ks = [k for k in out["checks"]]; y = np.arange(len(ks))[::-1]
for yy, k in zip(y, ks):
    v = out["checks"][k]; c = col[k.split()[0]]
    ax.plot(v["band"], [yy, yy], color=c, lw=6, alpha=0.3, solid_capstyle="round")
    ax.plot(v["pred"], yy, "|", color=c, ms=12, mew=2); ax.plot(v["obs"], yy, "o", color="#1f1f1f", ms=5)
ax.set_yticks(y); ax.set_yticklabels([k.replace("to_", "→ ") for k in ks], fontsize=8)
ax.set_xlabel(f"events in frames {SPLIT}-{NT - 1} (count)"); ax.set_xscale("symlog", linthresh=5)
ax.plot([], [], "|", color="#6b6b6b", ms=10, mew=2, label="predicted from frames 0-24 (band 90 %)"); ax.plot([], [], "o", color="#1f1f1f", ms=5, label="observed")
ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_title(f"Held-out Si dynamics: {n_in} of {len(ks)} inside the band", fontsize=9.5, loc="left")
fig.tight_layout(); fig.savefig("dynamics_heldout.png", dpi=170)
