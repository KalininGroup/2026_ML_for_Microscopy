"""Figure 1, Nanosurf's own 40 images only: (a) forward, backward and their difference after removing the feedback delay, (b) share of surface by feature size, (c) Detail against repeat scans of the same spot."""
import json, numpy as np, afmq, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
V = json.load(open("results/validation.json"))["real"]; d = np.load("data/silicon.npz"); M = json.loads(str(d["meta"])); S = V["scans"]
C = dict(Albert="#257de0", Bob="#f47230", Clara="#00b894", Diana="#f2a600"); MK = dict(Albert="o", Bob="s", Clara="^", Diana="D")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial"], "savefig.dpi": 220, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6)); fig.subplots_adjust(wspace=.32, left=.05, right=.99, top=.84, bottom=.15)
i0 = next(i for i in range(40) if M[i]["name"] == "Diana_B_4"); F = afmq.flatten(d["topo_for"][i0].astype(float)); B = afmq.flatten(d["topo_bac"][i0].astype(float))
ph = afmq.spectra(F, B, 1000.)["phase"]; B = np.fft.irfft(np.fft.rfft(B, axis=1) * np.exp(1j * ph), B.shape[1], axis=1)   # undo the delay between passes
c = slice(180, 320); lo, hi = np.percentile(F[c, c], [1, 99]); ax[0].axis("off")
for j, (z, t) in enumerate([(F, "Forward"), (B, "Backward"), (F - B, "Difference")]):
    a = ax[0].inset_axes([j * .345, .02, .31, .86]); a.imshow(z[c, c], cmap="gray", vmin=lo, vmax=hi); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=10)
    if j: ax[0].text(j * .345 - .018, .45, "−" if j == 1 else "=", transform=ax[0].transAxes, ha="center", va="center", fontsize=14)
ax[0].set_title("Surface repeats, noise does not", pad=14)
nd = (F - B)[:, 20:-20].std() / np.sqrt(2); print("noise per pass from the difference", round(nd, 3))
SN = json.load(open("results/surface_noise.json")); fr = np.array(SN[0]["f"]); w = 1 / fr[1:]
for p in C:
    cc = np.median([o["coh"] for o in SN if o["probe"] == p], 0)[1:] * 100; ax[1].plot(w, cc, c=C[p], lw=1.8, label=p)
ax[1].axhline(50, c="#aaa", ls="--", lw=1); ax[1].set_xscale("log"); ax[1].set(xlim=(500, 3.5), ylim=(0, 100), xlabel="Feature size (nm)", ylabel="Share that is real surface (%)", title="Where surface ends and noise begins")
ax[1].set_xticks([300, 100, 30, 10, 5]); ax[1].set_xticklabels(["300", "100", "30", "10", "5"])
ax[1].legend(frameon=False, fontsize=8.5, loc="lower left"); ax[1].text(450, 53, "half surface, half noise", fontsize=8, color="#888")
ax[1].annotate("smaller than ~6 nm:\nmostly noise", xy=(5, 25), xytext=(30, 22), fontsize=8.5, color="#444", arrowprops=dict(arrowstyle="->", color="#888"))
for p in C:
    q = [(x["pred"], x["seen"]) for x in V["pairs"] if x["probe"] == p]
    if q: ax[2].scatter(*zip(*q), s=40, c=C[p], marker=MK[p], edgecolor="white", lw=.8, zorder=3)
ax[2].plot([.7, 1], [.7, 1], c="#aaa", lw=1, ls="--", zorder=1); ax[2].text(.765, .9, "dashed line:\nprediction = later scan", fontsize=8, color="#888")
P = V["pairs"]; ax[2].set(xlim=(.76, .92), ylim=(.76, .92), xlabel="Detail of one scan (its own two passes)", ylabel="Agreement with a later scan of the same spot", title=f"Detail is real surface ({len(P)} repeat pairs)"); ax[2].set_aspect("equal")
for a, t in zip(ax, "abc"): a.text(-.13, 1.13, t, transform=a.transAxes, fontsize=13, fontweight="bold")
fig.savefig("figures/1_nanosurf_scores.png", bbox_inches="tight", pad_inches=.03)
pr = np.array([x["pred"] for x in P]); se = np.array([x["seen"] for x in P]); print(len(P), pr.mean().round(3), se.mean().round(3), np.corrcoef(pr, se)[0, 1].round(2))
for p in C: I=[i for i in range(40) if M[i]["name"].startswith(p)]; print(p, round(min(S[i]['Q'] for i in I),2), round(max(S[i]['Q'] for i in I),2), round(min(S[i]['tip_y'] for i in I),1), round(max(S[i]['tip_y'] for i in I),1))
