"""Silicon or tantalum, particles inside the niobium barrier only (inside the wire's circle). Uses si_or_ta.npz/json written by si_or_ta.py."""
import json, os, sys
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, binary_dilation
sys.path.insert(0, os.getcwd()); import si_or_ta as s
OUT = os.environ["QD_OUT"]; z = np.load(f"{OUT}/si_or_ta.npz"); r = json.load(open(f"{OUT}/si_or_ta.json")); law = r["physics"]; res = {}
for k in ("ring1_200um", "ring2_440um"):
    q = r[k]; cal = tuple(q["cal"]); e = z[f"{k}_e"]; a, b = z[f"{k}_particles_inside"], z[f"{k}_around_inside"]
    res[k] = dict(number=q["regions"]["particles, inside the barrier"]["number"], **s.about(a, b, e, cal, law), scale_free=s.free_scale(a, b, e, cal))
    print(k, json.dumps(res[k]))
json.dump(res, open(f"{OUT}/inside_only.json", "w"), indent=1)
k = "ring2_440um"; q = r[k]; cal = tuple(q["cal"]); e = z[f"{k}_e"]; de = e[1] - e[0]; x = (cal[0] + cal[1] * e) / 1e3; um = 440 / z[f"{k}_map_nb"].shape[0]
ORANGE, BLUE, GREY = "#E69F00", "#0072B2", "#666666"; plt.rcParams.update({"font.size": 14})
inside = z[f"{k}_mask_spot"] & binary_dilation(z[f"{k}_mask_filaments"], iterations=int(round(2 / um)))
fig, ax = plt.subplots(1, 3, figsize=(21, 6.4), gridspec_kw=dict(width_ratios=[.85, 1, 1.1], wspace=.22))
a = ax[0]; n = gaussian_filter(z[f"{k}_map_nb"], .7); a.imshow(n, cmap="gray", vmax=np.percentile(n, 99.8), extent=(0, 440, 440, 0))
g = np.linspace(.55, 439.45, n.shape[0]); a.contour(g, g, gaussian_filter(inside.astype(float), 1), [.3], colors=ORANGE, linewidths=2.4)
a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False); a.plot([15, 115], [425] * 2, color="w", lw=5); a.text(65, 412, "100 µm", color="w", ha="center", va="bottom", fontweight="bold", bbox=dict(fc="k", ec="none", pad=2))
a.set_title(f"Nb map; orange: the {res[k]['number']} particles\ninside the barrier (the only ones used)")
a = ax[1]; p, b = z[f"{k}_particles_inside"], z[f"{k}_around_inside"]; m = (x > 1.56) & (x < 1.92); P = res[k]["net_counts"]
a.errorbar(x[m], (p - b)[m], np.sqrt(p + b)[m], fmt="o", color="k", ms=5, lw=1.2, label="particles minus surroundings"); a.plot(x[m], P * s.family(e, de, s.SI, cal)[m], color=ORANGE, lw=3, label="if all Si"); a.plot(x[m], P * s.family(e, de, s.TA_M, cal)[m], color=BLUE, lw=3, ls="--", label="if all Ta")
a.set_xlabel("X-ray energy (keV)"); a.set_ylabel("counts per channel"); a.set_title("The peak sits where silicon does"); a.legend(frameon=False, fontsize=12, loc="upper left"); a.set_ylim(top=a.get_ylim()[1] * 1.25)
a = ax[2]; y = z[f"{k}_filaments"]; m = (e > s.HIGH[0]) & (e < s.HIGH[1]); u = x[m]; c = np.polyfit(u, y[m], 2); G = 8; t = lambda v: v[:len(v) // G * G].reshape(-1, G); N = q["regions"]["filaments"]["pixels"] * q["pure_copper_CuKa_per_pixel"] * law["Lb_over_CuKa"] / 100
L = s.family(e, de, [(9343.1, 1.0), (9651.8, s.pure("Ta Lb2") / s.pure("Ta Lb1"))], cal)[m]; a.errorbar(t(u).mean(1), t(y[m] - np.polyval(c, u)).mean(1), np.sqrt(t(y[m]).sum(1)) / G, fmt="o", color="k", ms=5, lw=1.2, label="filament zone, smooth background removed")
for pc, ls in ((2, "--"), (7.5, "-")): a.plot(u, pc * N * L, color=BLUE, lw=3, ls=ls, label=f"expected with {pc} % Ta by mass")
a.axhline(0, color=GREY, lw=1); a.set_xlabel("X-ray energy (keV)"); a.set_title("Filament zone: no L lines of tantalum"); a.legend(frameon=False, fontsize=12)
plt.savefig(f"{OUT}/wire.png", dpi=80, bbox_inches="tight"); print("figure", f"{OUT}/wire.png")
