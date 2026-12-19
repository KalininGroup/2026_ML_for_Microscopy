"""Faint faults test: add damage at or below each scan's own noise level and check whether Q notices."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import afmq

d = np.load("data/silicon.npz", allow_pickle=True)
F, B = d["topo_for"].astype(float), d["topo_bac"].astype(float)
meta = json.loads(str(d["meta"])); probes = [m["name"].split("_")[0] for m in meta]
N, SIZE = len(F), 1000.0
LEVELS = [0.25, 0.5, 1.0]; SIGMAS = [0.5, 0.75, 1.0]
ny, nx = F.shape[1:]; px = SIZE / nx
yy, xx = np.mgrid[0:ny, 0:nx] * px; th = 0.3
STRIPE = np.sin(2 * np.pi * (xx * np.cos(th) + yy * np.sin(th)) / 30.0); STRIPE /= STRIPE.std()

def fault(kind, lev, f, b, n, rng):
    if kind == "noise": return f + rng.normal(0, lev * n, f.shape), b + rng.normal(0, lev * n, b.shape)
    if kind == "lines": return f + rng.normal(0, lev * n, (ny, 1)), b + rng.normal(0, lev * n, (ny, 1))
    if kind == "stripes": return f + lev * n * STRIPE, b + lev * n * STRIPE
    if kind == "smooth": return gaussian_filter(f, lev), gaussian_filter(b, lev)

KINDS = {"noise": LEVELS, "lines": LEVELS, "stripes": LEVELS, "smooth": SIGMAS}
ns, ss, Q0, rows = [], [], [], []
res = {k: {str(l): dict(Q=[], vis=[], vis_flat=[]) for l in L} for k, L in KINDS.items()}
for i in range(N):
    f, b = F[i], B[i]; af, ab = afmq.flatten(f), afmq.flatten(b)
    n = np.std(af - ab) / np.sqrt(2); s = np.sqrt(max(np.cov(af.ravel(), ab.ravel())[0, 1], 0)); img = af.std()
    ns.append(n); ss.append(s); Q0.append(afmq.score(f, b, SIZE)["Q"])
    for k, L in KINDS.items():
        for l in L:
            rng = np.random.default_rng(1000 * i + list(KINDS).index(k) * 37 + int(100 * l))
            f2, b2 = fault(k, l, f, b, n, rng)
            r = res[k][str(l)]; r["Q"].append(afmq.score(f2, b2, SIZE)["Q"])
            r["vis"].append(float(np.std(f2 - f) / img)); r["vis_flat"].append(float(np.std(afmq.flatten(f2) - af) / img))
    print(i, meta[i]["name"], "n=%.4f s=%.4f Q0=%.3f" % (n, s, Q0[-1]), flush=True)

Q0 = np.array(Q0); probes = np.array(probes)
scat = {p: float(Q0[probes == p].std()) for p in sorted(set(probes))}
thr = np.array([2 * scat[p] for p in probes])
print("\nmedian n = %.4f nm, median s = %.4f nm, median s/n = %.2f" % (np.median(ns), np.median(ss), np.median(np.array(ss) / np.array(ns))))
print("per-probe Q scatter (std):", {p: round(v, 4) for p, v in scat.items()}, "counts:", {p: int((probes == p).sum()) for p in scat})
summary = {}
print("\n%-8s %-6s %9s %13s %10s %9s" % ("fault", "level", "visible%", "visible%flat", "medQdrop", "noticed"))
for k, L in KINDS.items():
    for l in L:
        r = res[k][str(l)]; drop = Q0 - np.array(r["Q"]); nt = int((drop > thr).sum())
        summary[f"{k}_{l}"] = dict(fault=k, level=l, visible_pct=100 * float(np.median(r["vis"])), visible_pct_after_flatten=100 * float(np.median(r["vis_flat"])),
                                   median_Q_drop=float(np.median(drop)), noticed=nt, of=N)
        print("%-8s %-6s %9.1f %13.1f %10.4f %6d/%d" % (k, l, 100 * np.median(r["vis"]), 100 * np.median(r["vis_flat"]), np.median(drop), nt, N))
json.dump(dict(median_noise_nm=float(np.median(ns)), median_surface_nm=float(np.median(ss)), noise_nm=list(map(float, ns)), surface_nm=list(map(float, ss)),
               Q_untouched=Q0.tolist(), probe_scatter=scat, summary=summary, per_scan={k: {l: v["Q"] for l, v in L.items()} for k, L in res.items()}),
          open("results/faint_faults.json", "w"), indent=1)

# ---- figure ----
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "figure.facecolor": "white"})
i = int(np.argsort(Q0)[len(Q0) // 2]); f, b = F[i], B[i]; af = afmq.flatten(f); ab = afmq.flatten(b); n = np.std(af - ab) / np.sqrt(2)
rng = np.random.default_rng(7)
panels = [("untouched", f, b)] + [(t, *fault(k, l, f, b, n, rng)) for t, k, l in
          [("extra noise (1x own noise)", "noise", 1.0), ("faint stripes (1x own noise)", "stripes", 1.0), ("smoothed (sigma 1 px)", "smooth", 1.0)]]
crop = (slice(180, 320), slice(180, 320)); lo, hi = np.percentile(af[crop], [1, 99])
fig = plt.figure(figsize=(14, 4.4)); gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 1, 0.15, 2.0])
for j, (t, f2, b2) in enumerate(panels):
    ax = fig.add_subplot(gs[0, j]); ax.imshow(afmq.flatten(f2)[crop], cmap="gray", vmin=lo, vmax=hi); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("%s\nQ = %.2f" % (t, afmq.score(f2, b2, SIZE)["Q"]), fontsize=9)
ax = fig.add_subplot(gs[0, 5]); names = {"noise": "extra noise", "lines": "line jumps", "stripes": "faint stripes", "smooth": "smoothing"}
w = 0.26; cols = ["#c6dbef", "#6baed6", "#08519c"]
for m, k in enumerate(KINDS):
    for q, l in enumerate(KINDS[k]):
        v = summary[f"{k}_{l}"]["noticed"]; ax.bar(m + (q - 1) * w, v, w, color=cols[q], label=(["0.25x / 0.5 px", "0.5x / 0.75 px", "1x / 1 px"][q] if m == 0 else None))
        ax.text(m + (q - 1) * w, v + 0.5, str(v), ha="center", fontsize=8)
ax.set_xticks(range(4)); ax.set_xticklabels([names[k] for k in KINDS]); ax.set_ylim(0, 44); ax.axhline(40, color="0.7", lw=0.8)
ax.set_ylabel("scans where Q dropped clearly (of 40)"); ax.legend(title="strength (x own noise / blur)", fontsize=8, title_fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.set_title("How often Q notices the faint damage", fontsize=10)
fig.text(0.01, 0.01, "Same real scan, 140 x 140 pixel crop, same grey scale. Damage is at or below the scan's own noise level.", fontsize=8, color="0.3")
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig("figures/17_faint_faults.png", dpi=150, facecolor="white")
print("saved")
