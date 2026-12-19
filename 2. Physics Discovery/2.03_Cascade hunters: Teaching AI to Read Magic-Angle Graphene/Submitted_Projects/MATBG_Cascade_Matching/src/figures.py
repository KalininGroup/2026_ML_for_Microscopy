"""Figures for the summary and the slides. fig1: one hard item, with and without axis calibration. fig2: neutrality spectra, IPT vs QMC vs samples."""
import pickle, inspect, textwrap, sys, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matcher; from matcher import Matcher, IDX
from cascade_hunters.io import load_theory
from scipy.ndimage import gaussian_filter1d
import qmc_gap as q
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888", "axes.labelcolor": "#222"})
src = textwrap.dedent(inspect.getsource(Matcher.loss)).replace("return .5*", "s.gm = gm\n    return .5*"); ns = dict(vars(matcher)); exec(src, ns)  # same forward model as the frozen matcher, but it keeps the model map
lab = lambda r: f"θ {r['theta']:.2f}°, ε {r['eps']:g}, w₀/w₁ {r['w0w1']:g}"
def fig1(dev):
    S = {s["id"]: s for s in pickle.load(open("results/synth_val.pkl", "rb"))}; R = pickle.load(open("results/m_val.pkl", "rb")); M = Matcher(dev); lo, hi = M.lo.clone(), M.hi.clone(); names = [r["name"] for r in IDX]
    C = [i for i in R if S[i]["level"] == "hard" and S[i]["profile"] == "miscalibrated"]; C.sort(key=lambda i: -abs(S[i]["params"]["V_cnp"])-abs(S[i]["params"]["dV_per_nu"]-9.5))
    for i in C:
        s = S[i]; d, g, b = (s[k].astype(float) for k in ("didv", "gate", "bias")); M.lo, M.hi = lo.clone(), hi.clone(); M.lo[:5] = 0; M.hi[:5] = 0; L0, P0 = M.fit(d, g, b)
        k0 = int(L0.argmin()); t = names.index(s["cascade"]); bad = abs(IDX[k0]["eps"]-s["eps"]) > 1.001 or abs(IDX[k0]["theta"]-s["theta"]) > .021 or IDX[k0]["w0w1"] != s["w0w1"]
        if bad: break
    M.lo, M.hi = lo, hi; M.load(d, g, b, 1); out = []
    for k, p in ((k0, P0[k0]), (t, R[i][1][t])):
        ns["loss"](M, torch.tensor([k], device=dev), torch.tensor(p[None], device=dev, dtype=torch.float32)); out.append(M.gm[0].cpu().numpy().T)
    print(i, s["cascade"], "no calibration ->", IDX[k0]["name"], "loss", L0.min(), "| calibrated loss", R[i][0].min(), "fit", np.round(R[i][1][t], 3), "truth", s["params"]["V_cnp"], s["params"]["dV_per_nu"]/9.5-1, s["params"]["dE0"], s["params"]["gamma_tip"])
    f, ax = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True, layout="constrained")
    for a, m, h in zip(ax, (d, out[0], out[1]), ("Planted item (hard)\ntruth: "+lab(IDX[t]), "Best map, axes assumed exact\nwrong: "+lab(IDX[k0]), "Best map, axes fitted\ncorrect: "+lab(IDX[t]))):
        x = m/np.abs(m).mean(0); a.pcolormesh(g, b, x, cmap="magma", vmin=0, vmax=np.percentile(x, 99), shading="nearest", rasterized=True); a.set_title(h, fontsize=13, loc="left"); a.set_xlabel("Gate (V)")
    ax[0].set_ylabel("Bias (mV)"); f.savefig("figures/fig1_calibration.png", dpi=200)
def fig2():
    col = {"IPT f+c th1.04_xi10_eps6": ("IPT, θ 1.04°, ε 6, w₀/w₁ 0.8", "#c2410c"), "QMC THF 11.6K": ("CT-QMC, same parameters (θ 1.05°, ε 6)", "#0f766e"), "Wong 2020": ("Wong 2020 (STM)", "#444"), "Oh 2021": ("Oh 2021 (STM)", "#444")}
    f, ax = plt.subplots(4, 1, figsize=(6.6, 7.2), sharex=True, layout="constrained"); D = {l: (d, n, w) for l, d, n, w in q.sets()}
    for a, (k, (t, c)) in zip(ax, col.items()):
        d, n, w = D[k]; j = np.abs(n) <= .15; y = gaussian_filter1d(d[:, j].mean(1), 2.5/(w[1]-w[0])); m = np.abs(w) <= 39.5; W, y = w[m], y[m]/y[m].max(); a.fill_between(W, y, color=c, alpha=.15, lw=0); a.plot(W, y, color=c, lw=2)
        p = W[W > 3][y[W > 3].argmax()]; z = W[W < -3][y[W < -3].argmax()]; a.annotate("", (z, 1.12), (p, 1.12), arrowprops=dict(arrowstyle="<->", color="#222", lw=1.3), annotation_clip=False); a.text((p+z)/2, 1.17, f"{p-z:.1f} meV", ha="center", fontsize=13, weight="bold", color="#222")
        a.set_title(t, fontsize=13, loc="left", color="#222"); a.set_ylim(0, 1.42); a.set_yticks([]); a.spines["left"].set_visible(False)
    ax[-1].set_xlabel("Energy (meV), at charge neutrality"); ax[-1].set_xlim(-40, 40); f.savefig("figures/fig2_gap.png", dpi=200)
if __name__ == "__main__":
    fig2(); fig1(f"cuda:{torch.cuda.device_count()-1}")
