"""Markov forecast of the Si class mix. Classes as in dynamics_heldout.py (3f embedded, 3f next to an open site,
edge, 4f+), from dynamics_events.json (written by dynamics_heldout.py).
A per-frame transition matrix P between classes is estimated from the Si that stay or jump in frame pairs 0-23
(a lost Si leaves the census; new Si are assumed to enter with the current class mix, so only fractions are
modelled). Starting from the observed mix in frames 20-24, P is applied frame by frame to predict the mix in
frames 25-49, compared with two baselines: the mix stays as in frame 24 (persistence) and the mean mix of frames 0-24.
Band: block bootstrap of the training events (blocks of 4 frames) plus the binomial noise of a frame's census.
Long-dose limit: the stationary mix of P fitted on all frames. -> markov_forecast.json/.png"""
import json, numpy as np
K = ["3f", "3f_open", "edge", "4f+"]; SPLIT = 24
d = json.load(open("dynamics_events.json")); EV, SI = d["events"], d["si"]; NT = len(SI)
obs = np.array([[sum(c == k for c in SI[t]) for k in K] for t in range(NT)], float); n_t = obs.sum(1); f_obs = obs / n_t[:, None]
def tmat(ev):
    M = np.full((len(K), len(K)), 0.5 / len(K))  # weak uniform prior (0.5 count per row) so empty rows stay defined
    for t, c, o, c2 in ev:
        if o != "lost" and c in K and c2 in K: M[K.index(c), K.index(c2)] += 1
    return M / M.sum(1, keepdims=True)
def run(P, f0, n): out = [f0]; [out.append(out[-1] @ P) for _ in range(n)]; return np.array(out)
A = [e for e in EV if e[0] < SPLIT]; P = tmat(A)
f0 = f_obs[SPLIT - 4:SPLIT + 1].mean(0); t0 = SPLIT  # start state: frames 20-24, placed at frame 24
pred = run(P, f0, NT - 1 - t0)  # frames 24..49
rng = np.random.default_rng(0); blocks = sorted({e[0] // 4 for e in A}); sims = []
for _ in range(1000):
    Pb = tmat([e for b in rng.choice(blocks, len(blocks)) for e in A if e[0] // 4 == b])
    fb = run(Pb, f0, NT - 1 - t0)
    sims.append(np.array([rng.multinomial(int(n_t[t0 + i]), fb[i] / fb[i].sum()) / n_t[t0 + i] for i in range(len(fb))]))
sims = np.array(sims); lo, hi = np.percentile(sims, [5, 95], axis=0)
test = slice(t0 + 1, NT); fo = f_obs[test]
base = dict(markov=pred[1:], persistence=np.tile(f_obs[t0], (NT - 1 - t0, 1)), train_mean=np.tile(f_obs[:t0 + 1].mean(0), (NT - 1 - t0, 1)))
w = n_t[test] / n_t[test].sum()
rmse = {k: {c: float(np.sqrt(np.sum(w * (v[:, i] - fo[:, i]) ** 2))) for i, c in enumerate(K)} for k, v in base.items()}
for k in rmse: rmse[k]["all"] = float(np.sqrt(np.mean([rmse[k][c] ** 2 for c in K])))
inside = ((fo >= lo[1:]) & (fo <= hi[1:])).mean(0)
Pall = tmat(EV); evals, evecs = np.linalg.eig(Pall.T); st = np.real(evecs[:, np.argmin(abs(evals - 1))]); st /= st.sum()
lam2 = sorted(abs(evals))[-2]
last10 = lambda f: f[-10:].mean(0)
print("transition matrix P (frames 0-23), row = class at t, column = class at t+1:")
print("        " + " ".join(f"{k:>7s}" for k in K))
for i, k in enumerate(K): print(f"{k:7s} " + " ".join(f"{v:7.2f}" for v in P[i]))
print(f"\nstart mix (frames 20-24): " + ", ".join(f"{k} {v:.2f}" for k, v in zip(K, f0)))
print("mix in frames 40-49: observed " + ", ".join(f"{k} {v:.2f}" for k, v in zip(K, last10(f_obs))) +
      " | Markov " + ", ".join(f"{k} {v:.2f}" for k, v in zip(K, pred[-10:].mean(0))))
print("weighted RMSE of the class fractions over frames 25-49 (lower is better):")
for k, r in rmse.items(): print(f"  {k:12s} " + ", ".join(f"{c} {r[c]:.3f}" for c in K) + f"; all {r['all']:.3f}")
print("share of test frames inside the Markov 90 % band: " + ", ".join(f"{k} {v:.2f}" for k, v in zip(K, inside)))
print(f"long-dose limit (P from all frames): " + ", ".join(f"{k} {v:.2f}" for k, v in zip(K, st)) + f"; mixing time ~{-1 / np.log(lam2):.1f} frames")
json.dump(dict(classes=K, split=SPLIT, P_train=P.tolist(), P_all=Pall.tolist(), start=f0.tolist(), frames=list(range(t0, NT)),
               pred=pred.tolist(), band_lo=lo.tolist(), band_hi=hi.tolist(), observed=f_obs.tolist(), n_si=n_t.tolist(),
               rmse=rmse, inside=dict(zip(K, inside.tolist())), stationary=dict(zip(K, st.tolist())), mixing_frames=float(-1 / np.log(lam2))),
          open("markov_forecast.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
col = {"3f": "#257de0", "3f_open": "#6a4ce2", "edge": "#f47230", "4f+": "#00b894"}
fig, ax = plt.subplots(figsize=(6.6, 3.6)); tt = np.arange(t0, NT)
for i, k in enumerate(K):
    ax.plot(np.arange(NT), f_obs[:, i], "o", ms=2.5, color=col[k], alpha=0.55)
    ax.fill_between(tt, lo[:, i], hi[:, i], color=col[k], alpha=0.15, lw=0); ax.plot(tt, pred[:, i], color=col[k], lw=2, label=k.replace("_", ", "))
ax.axvline(SPLIT, color="#6b6b6b", lw=1, ls="--"); ax.text(SPLIT - 0.5, 0.97, "fit | forecast", ha="right", va="top", fontsize=8, color="#6b6b6b", transform=ax.get_xaxis_transform())
ax.set_xlabel("frame (33.5 s, 6.3e5 e/Å² each)"); ax.set_ylabel("fraction of Si"); ax.set_ylim(0, 0.85)
ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_title("Si class mix: Markov chain fitted on frames 0-23, forecast for 25-49 (band 90 %)", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig("markov_forecast.png", dpi=170)
