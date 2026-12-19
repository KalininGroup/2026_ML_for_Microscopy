import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi
BLUE, ORANGE, AQUA, YELLOW, GRAY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#d0d0d0", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
def clean(ax):
    ax.grid(axis="y", color="#ececec", lw=1); ax.set_axisbelow(True)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)

# ---------- Fig 1: physics, class brightness vs voltage (quenched specimen, 3 instruments)
R = "../michack3-reliable-sem/data/raw"; D = "extra/dev"
meta = pd.read_excel(f"{R}/Metadata_All_Samples.xlsx")
CL = {"Eutectic carbide": ((255, 0, 255), BLUE), "Retained austenite": ((247, 148, 29), ORANGE),
      "Martensite": (None, AQUA)}
m = meta[(meta.Detector == "BSE") & (meta["Dwell Time cat"] == "high") & (meta.Sample == "Q980_0h_WC") & (~meta.SEM.str.startswith("Helios G4"))]
pts = {k: {5: [], 10: [], 20: []} for k in CL}
for _, r in m.iterrows():
    fid = int(r["File Name"]); base = R if (r.SEM == "Helios NanoLab" and r.Voltage == 10000) else D
    try:
        im = np.asarray(Image.open(f"{base}/Images/{fid}.png").convert("L")).astype(float)
        mk = np.asarray(Image.open(f"{base}/Masks/{fid}_Mask.png").convert("RGB"))
    except FileNotFoundError: continue
    lo, hi = np.percentile(im, [1, 99]); im = (im - lo) / (hi - lo)
    for k, (c, _) in CL.items():
        sel = (np.all(mk == (135, 100, 65), -1) | np.all(mk == (255, 255, 0), -1)) if c is None else np.all(mk == c, -1)
        if sel.mean() > 0.02: pts[k][r.Voltage // 1000].append(im[sel].mean())
fig, ax = plt.subplots(figsize=(7.2, 4.6)); clean(ax)
xs = np.array([5, 10, 20])
for k, (_, col) in CL.items():
    for j, v in enumerate(xs):
        ax.scatter(np.full(len(pts[k][v]), v) + (list(CL).index(k) - 1) * 0.35, pts[k][v], s=14, color=col, alpha=0.35, lw=0)
    med = [np.median(pts[k][v]) for v in xs]
    ax.plot(xs, med, color=col, lw=2, marker="o", ms=7, mec="white", mew=2)
    ax.text(20.6, med[-1], k, color=INK, va="center", fontsize=10)
ax.set_xticks(xs); ax.set_xticklabels(["5 kV", "10 kV", "20 kV"]); ax.set_xlim(3.5, 25.5)
ax.set_ylabel("Mean BSE brightness of labelled phase\n(normalised per image)")
ax.set_title("At 5 kV the carbide loses its contrast and meets retained austenite", loc="left", color=INK, fontsize=12)
ax.text(5, 0.12, "Quenched specimen (980 °C, 0 h, water); 4 regions (2 etchants x 2 scales) x 3 microscopes. Lines: median.", fontsize=8, color=MUTED)
ax.set_ylim(0.05, 0.85); plt.tight_layout(); plt.savefig("figs/fig1_physics_brightness_vs_kV.png", dpi=160); plt.close()

# ---------- Fig 2: error by voltage, development vs lockbox
dev = json.load(open("devan.json"))
LBR = json.load(open("lockbox_results.json"))
pv2 = json.load(open("policy_v2_dev.json"))["rows"]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
for ax, title, low, high, pol in [
    (axs[0], "Development: 3 microscopes, specimen held out",
     {v: np.mean([abs(u["e_low"]) for u in dev if u["voltage"] == v * 1000]) for v in (5, 10, 20)},
     {v: np.mean([abs(u["e_ds"]) for u in dev if u["voltage"] == v * 1000]) for v in (5, 10, 20)},
     {v: np.mean([r["err"] for r in pv2 if r["voltage"] == v * 1000 and r["accepted"]]) for v in (5, 10, 20)}),
    (axs[1], "Lockbox: unseen microscope (Helios G4 PFIB)",
     {v: np.mean([r["err"] for r in LBR["always low"] if r["inst"].endswith(f"{v}kV")]) for v in (5, 10, 20)},
     {v: np.mean([r["err"] for r in LBR["always high"] if r["inst"].endswith(f"{v}kV")]) for v in (5, 10, 20)},
     {v: np.mean([r["err"] for r in LBR["prior + evidence policy"] if r["voltage"] == v * 1000 and r["accepted"]]) for v in (5, 10, 20)})]:
    clean(ax); x = np.arange(3); w = 0.26
    for i, (lab, d, col) in enumerate([("Cheap image (low dwell)", low, GRAY), ("High dwell", high, BLUE), ("Our policy (accepted)", pol, ORANGE)]):
        vals = [d[v] for v in (5, 10, 20)]
        ax.bar(x + (i - 1) * w, vals, w * 0.92, color=col, label=lab, edgecolor="white", lw=1.5)
    ax.axhline(5, color=INK, lw=1, ls=(0, (3, 3))); ax.text(2.45, 5.3, "5 pp tolerance", fontsize=8, color=MUTED, ha="right")
    ax.set_xticks(x); ax.set_xticklabels(["started at 5 kV", "10 kV", "20 kV"]); ax.set_title(title, loc="left", fontsize=10.5, color=INK)
axs[0].set_ylabel("Carbide fraction error (pp)"); axs[0].legend(frameon=False, fontsize=9, loc="upper right")
plt.tight_layout(); plt.savefig("figs/fig2_error_by_voltage.png", dpi=160); plt.close()

# ---------- Fig 3: error vs cost, dev and lockbox
def pts_dev():
    return [("Cheap image", 1.0, 10.31), ("Always high dwell", 22.7, 7.55), ("Dwell-only policy", 7.8, 8.69),
            ("Prior + evidence policy", 16.5, 3.31), ("Always re-acquire at 20 kV", 19.2, 3.05)]
def pts_lb():
    return [("Cheap image", 1.0, 8.77), ("Always high dwell", 21.0, 4.37), ("Dwell-only policy", 5.9, 7.46),
            ("Prior + evidence policy", 13.6, 5.61), ("Always re-acquire at 20 kV", 15.0, 5.24)]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
for ax, title, P in [(axs[0], "Development (103 acquisitions)", pts_dev()), (axs[1], "Lockbox (33 acquisitions, unseen microscope)", pts_lb())]:
    clean(ax)
    for n, c, e in P:
        col = ORANGE if "Prior" in n else (BLUE if "policy" in n else GRAY)
        ax.scatter(c, e, s=80, color=col, edgecolor="white", lw=2, zorder=3)
        ax.annotate(n, (c, e), xytext=(6, 6), textcoords="offset points", fontsize=8.5, color=INK)
    ax.set_xlabel("Cost per region (multiples of one cheap image; kV change counted as one high-dwell image)")
    ax.set_title(title, loc="left", fontsize=10.5, color=INK); ax.set_xlim(-1, 30)
axs[0].set_ylabel("Carbide fraction error, all regions (pp)"); axs[0].set_ylim(0, 12)
plt.tight_layout(); plt.savefig("figs/fig3_error_vs_cost.png", dpi=160); plt.close()
print("ok")
