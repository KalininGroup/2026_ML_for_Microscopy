"""3.19 Know when to stop: estimate, risk, and decision per region. python policy.py   (reads out/res_gpu*.json, selection.csv of the starter)

Estimate: mean carbide fraction of four segmenters (2 architectures x 2 seeds) trained on the other two specimens.
Risk: how much the four models and three zoom levels disagree on the image already taken. Predicted error = a + b * disagreement, a, b >= 0, fitted on the
two training specimens only, with models that saw just one of them (trained on A, tested on B, and the reverse).
Sequential rule, one region at a time: take low BSE; if the predicted error is above `ask`, take high BSE; accept if the final predicted error is within the tolerance, else abstain.
"""
import csv, itertools, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
H = Path(__file__).parent; TOL = 5.; SEL = sys.argv[1] if len(sys.argv) > 1 else H / "selection.csv"
R = [r for g in (0, 1) for r in json.load(open(H / f"out/res_gpu{g}.json"))]; SPEC = sorted({r["specimen"] for r in R}); PX = 1024 * 1024
dw = {}
for r in csv.DictReader(open(SEL)):
    dw[(r["roi"], r["view"])] = float(r["dwell_s"]) * 1e6
def est(train, roi, view):
    q = [r for r in R if tuple(r["train"]) == tuple(sorted(train)) and r["roi"] == roi and r["view"] == view]; assert len(q) == 4
    h = np.array([r["hard"] for r in q]) * 100; s = np.array([r["hard_scales"] for r in q]) * 100
    return dict(f=h.mean(), dis=float(np.sqrt(h.var(ddof=1) + s.var(axis=1, ddof=1).mean())), true=100 * q[0]["true"], iou=np.mean([r["iou"] for r in q]))
ROI = {s: sorted({r["roi"] for r in R if r["specimen"] == s}) for s in SPEC}; V = ("bse_low", "bse_high"); rows = []; gates = {}
for held in SPEC:
    A, B = [s for s in SPEC if s != held]; inner = [est((a,), roi, v) for a, b in ((A, B), (B, A)) for roi in ROI[b] for v in V]
    x = np.array([e["dis"] for e in inner]); y = np.array([abs(e["f"] - e["true"]) for e in inner]); a, b = nnls(np.c_[np.ones_like(x), x], y)[0]; gates[held] = (round(a, 2), round(b, 2), round(float(np.corrcoef(x, y)[0, 1]), 2))
    mean = np.mean([e["true"] for e in inner])
    for roi in ROI[held]:
        e = {v: est((A, B), roi, v) for v in V}
        rows.append(dict(spec=held, roi=roi, true=e[V[0]]["true"], mean=mean, **{f"{k}_{n}": e[v][k] for v, n in zip(V, ("lo", "hi")) for k in ("f", "dis", "iou")}, **{f"risk_{n}": a + b * e[v]["dis"] for v, n in zip(V, ("lo", "hi"))}, **{f"c_{n}": dw[(roi, v)] * PX for v, n in zip(V, ("lo", "hi"))}))
def score(up, acc=None, key=None):
    out = []
    for s in SPEC:
        g = [(r, u, k) for r, u, k in zip(rows, up, acc if acc is not None else [1] * len(rows)) if r["spec"] == s]; e = [abs((r[key] if key else r["f_hi"] if u else r["f_lo"]) - r["true"]) for r, u, k in g if k]
        out.append((np.mean(e) if e else np.nan, len(e) / len(g), sum(v > TOL for v in e) / len(g), np.mean([r["c_lo"] + u * r["c_hi"] for r, u, k in g]) / 1e6))
    m = np.nanmean(out, 0); return dict(mae_pp=round(m[0], 2), coverage=round(m[1], 2), wrong_accept=round(m[2], 3), cost_M=round(m[3], 2), per_specimen=[round(float(o[0]), 2) for o in out])
n = len(rows); lo, hi = np.zeros(n, int), np.ones(n, int); rl, rh = (np.array([r[k] for r in rows]) for k in ("risk_lo", "risk_hi")); T = {"training_mean": score(lo, key="mean"), "always_low": score(lo), "always_high": score(hi)}
def batch(k, order):
    u = np.zeros(n, int)
    for s in SPEC: i = [j for j in range(n) if rows[j]["spec"] == s]; u[[i[q] for q in order(i)[:k]]] = 1
    return u
for k in (1, 2, 3):
    T[f"rank_top{k}of4"] = score(batch(k, lambda i: np.argsort(-rl[i], kind="stable"))); z = [score(batch(k, lambda i, g=np.random.default_rng(sd): g.permutation(4)))["mae_pp"] for sd in range(20)]
    al = []                                                                        # every possible choice of k regions per specimen: macro mean is separable
    for s in SPEC: i = [j for j in range(n) if rows[j]["spec"] == s]; al.append([np.mean([abs((rows[j]["f_hi"] if q in c else rows[j]["f_lo"]) - rows[j]["true"]) for q, j in enumerate(i)]) for c in itertools.combinations(range(4), k)])
    al = np.array([np.mean(c) for c in itertools.product(*al)]); T[f"random_{k}of4"] = dict(mae_seeds0_19=[round(min(z), 2), round(float(np.mean(z)), 2), round(max(z), 2)], mae_all_choices_mean=round(al.mean(), 2), share_of_choices_at_least_as_good_as_rank=round(float((al <= T[f"rank_top{k}of4"]["mae_pp"] + .005).mean()), 3))
for ask in (2., 3., 4., 5., 6.):
    u = (rl > ask).astype(int); T[f"sequential_ask{ask:g}"] = {**score(u, np.where(u, rh, rl) <= TOL), "upgraded": int(u.sum())}
json.dump(dict(gates_a_b_innercorr=gates, table=T, rows=rows), open(H / "policy.json", "w"), indent=1, default=float)
print("gate a, b, inner correlation", gates)
for k, v in T.items(): print(f"{k:18s}", v)
for r in rows: print(f"{r['roi']:28s} true {r['true']:5.1f} low {r['f_lo']:5.1f} (risk {r['risk_lo']:4.1f}) high {r['f_hi']:5.1f} (risk {r['risk_hi']:4.1f})")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3)); P = lambda k: (T[k]["cost_M"], T[k]["mae_pp"])
ax[0].plot(*zip(P("always_low"), *[P(f"rank_top{k}of4") for k in (1, 2, 3)], P("always_high")), "o-", color="#2a78d6", label="re-image the most uncertain 0 to 4 of 4")
for k in (1, 2, 3): z = T[f"random_{k}of4"]["mae_seeds0_19"]; c = P(f"rank_top{k}of4")[0]; ax[0].errorbar(c, z[1], [[z[1] - z[0]], [z[2] - z[1]]], fmt="s", color="#8a8a8a", capsize=3, label="random choice, seeds 0-19 (range)" if k == 1 else None)
ax[0].plot(*P("sequential_ask5"), "D", ms=9, color="#e34948", label=f"one by one, may abstain (accepts {T['sequential_ask5']['coverage']:.0%})")
ax[0].set_xlabel("cost: dwell time x pixels (million)"); ax[0].set_ylabel("error of carbide share (percentage points)"); ax[0].set_ylim(0, 3); ax[0].set_title("Error against cost (starter's best control: 14.3)", fontsize=11)
for s, c in zip(SPEC, ("#eb6834", "#2a78d6", "#1baf7a")):
    g = [r for r in rows if r["spec"] == s]; ax[1].scatter([r["risk_lo"] for r in g], [abs(r["f_lo"] - r["true"]) for r in g], color=c, label=s, s=45)
ax[1].axhline(TOL, color="k", lw=.8, ls="--"); ax[1].axvline(TOL, color="k", lw=.8, ls="--"); ax[1].set_xscale("log"); ax[1].set_xticks([1, 2, 5, 10, 25], ["1", "2", "5", "10", "25"]); ax[1].minorticks_off(); ax[1].set_ylim(0, 8); ax[1].set_xlabel("predicted error from the low-dwell image (pp)"); ax[1].set_ylabel("true error (pp)"); ax[1].set_title("Does the risk score see the errors?", fontsize=11)
for x in ax: x.grid(alpha=.25); x.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(H / "error_cost_coverage.png", dpi=150)
u = rl > 5
with open(H / "roi_results.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow("specimen roi reference_pct low_pct high_pct risk_low_pp risk_high_pp decision final_error_pp".split())
    for r, q in zip(rows, u): k = "hi" if q else "lo"; w.writerow([r["spec"], r["roi"], *(round(float(r[c]), 2) for c in ("true", "f_lo", "f_hi", "risk_lo", "risk_hi")), ("re-image, " if q else "") + ("accept" if r[f"risk_{k}"] <= TOL else "abstain"), round(float(abs(r[f"f_{k}"] - r["true"])), 2)])
