"""Figure 15: scans from another lab. Reads results/other_labs.json. Usage: python figure_other_labs.py <folder with the .jpk files> [file for the tuning plot]"""
import json, sys, warnings, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import afmq, other_labs; warnings.filterwarnings("ignore")
D = json.load(open("results/other_labs.json")); R = {r["name"]: r["untouched"] for r in D["scans"]}; N = len(D["scans"]) * len(D["kinds"])
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial"], "savefig.dpi": 220}); fig = plt.figure(figsize=(11, 4.0))
for i, (n, t) in enumerate((("Filament_11", "Good"), ("Rectangle_10H-3X_15", "Good"), ("Filament_19", "Ruined"))):
    a, _, size = other_labs.read_jpk(f"{sys.argv[1]}/{n}.jpk"); z = afmq.flatten(a); v = np.percentile(z, [1, 99.5]); ax = fig.add_axes([.005 + i * .197, .2, .187, .187 * 11 / 4.0]); ax.imshow(z, cmap="gray", vmin=v[0], vmax=v[1]); ax.axis("off")
    ax.set_title(t, fontsize=15, fontweight="bold", loc="left"); ax.text(0, -.05, f"Q  {R[n]['Q (ours)']:.2f}", transform=ax.transAxes, va="top", fontsize=17, fontweight="bold"); ax.text(0, -.19, f"SSIM  {R[n]['SSIM']:.2f}", transform=ax.transAxes, va="top", fontsize=15)
    if i == 0: ax.plot([.06 * a.shape[1], (.06 + 500 / size) * a.shape[1]], [.94 * len(a)] * 2, "w", lw=4); ax.text(.06 * a.shape[1], .91 * len(a), "500 nm", color="w", fontsize=12, fontweight="bold")
ax = fig.add_axes([.765, .03, .21, .69]); K = [("Q (ours)", "Q (ours)"), ("Pass difference", "Pass difference"), ("Ring correlation", "Ring correlation"), ("Plain correlation", "Plain correlation"), ("SSIM", "SSIM"), ("PSNR", "PSNR")]
for i, (k, t) in enumerate(K): v = sum(D["fooled"][k].values()); b = "bold" if i == 0 else "normal"; ax.barh(i, v, .66, color="#2a78d6" if i == 0 else "#b5b4ac"); ax.text(v + 3, i, v, va="center", fontsize=15, fontweight=b); ax.text(-4, i, t, va="center", ha="right", fontsize=14, fontweight=b)
ax.set(ylim=(5.6, -.6), xlim=(0, 140), xticks=[], yticks=[]); [ax.spines[s].set_visible(False) for s in ("top", "right", "bottom")]; fig.text(.625, .735, f"Damaged scans not detected, of {N}", fontsize=15, fontweight="bold")
fig.savefig("figures/15_other_labs.png", bbox_inches="tight", pad_inches=.03)

if len(sys.argv) > 2:                                     # score and true quality against feedback gain, mean of 12 simulated surfaces
    T = json.load(open("results/validation.json"))["tuning"]; g = np.arange(.3, 2.45, .15); q, t = (np.mean([[r[k] for r in run] for run in T], 0) for k in ("Q (ours)", "detail")); j = int(q.argmax()); print("best gain by Q %.2f, by true quality %.2f; true quality at Q's choice %.3f, best %.3f" % (g[j], g[t.argmax()], t[j], t.max()))
    plt.rcParams["savefig.dpi"] = 150; plt.rcParams["font.size"] = 18; fig, ax = plt.subplots(figsize=(10, 6.4)); ax.axvspan(.2, .6, color="#e9e8e2", lw=0); ax.axvspan(1.9, 2.5, color="#e9e8e2", lw=0)
    ax.text(.4, .03, "Too slow", ha="center"); ax.text(2.2, .03, "Shakes", ha="center"); ax.plot([g[j]] * 2, [0, q[j]], "--", color="k", lw=2); ax.text(g[j] + .04, .28, "Q picks\nthis setting", fontweight="bold", va="center")
    ax.plot(g, t, color="#6f6e68", lw=4); ax.plot(g, q, color="#2a78d6", lw=5); ax.plot(g[j], q[j], "o", ms=16, color="#2a78d6", mec="w", mew=3)
    ax.text(.95, .9, "Q, our score", ha="center", fontweight="bold"); ax.text(.82, .66, "True quality"); ax.set(xlim=(.2, 2.5), ylim=(0, 1), yticks=[0, .5, 1], xticks=[.5, 1, 1.5, 2], xlabel="Feedback gain (the setting we tune)"); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    fig.tight_layout(); fig.savefig(sys.argv[2])
