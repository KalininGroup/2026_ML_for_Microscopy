"""Figure of the README from the saved fit (nothing is fitted again): mystery recordings next to the fitted twin, and why Cc and dE cannot be told apart. python figure.py -> fit.png"""
from twin import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c2c2c2", "axes.titlesize": 12}); J = json.load(open(OUT + "mystery-A.json")); q = J["values"]
obs = dict(tem=np.load(D + "tem_focal_series.npz")["images"], diff=np.load(D + "diffraction_au.npz")["pattern"][None], stem=np.load(D + "stem_haadf_sto.npz")["image"][None]); sim = render(q)
fig = plt.figure(figsize=(14, 6.6), layout="constrained"); g = fig.add_gridspec(2, 4, width_ratios=(1, 1, 1, 1.7))
for j, (w, t, size, unit) in enumerate((("tem", "TEM image of gold, focus -90 nm", 20, "nm"), ("diff", "Diffraction of gold", None, ""), ("stem", "STEM image of SrTiO3", 5, "nm"))):
    k = 2 if w == "tem" else 0
    for i, (z, n) in enumerate(((obs[w][k], "recorded"), (sim[w][k], "fitted twin, no noise"))):
        z = np.asarray(z, float); z = np.log1p(z) if w == "diff" else z; a = fig.add_subplot(g[i, j]); r = np.asarray(obs[w][k], float); r = np.log1p(r) if w == "diff" else r; a.imshow(z, cmap="gray", vmin=np.percentile(r, 1), vmax=np.percentile(r, 99.7), extent=(0, size, size, 0) if size else None)
        a.set_title(t if i == 0 else ""); a.set_ylabel(n, fontsize=12)
        if size: a.set_xlabel(unit)
        else: a.set_xticks([]); a.set_yticks([]); a.set_xlabel("logarithmic scale")
a = fig.add_subplot(g[:, 3]); c, e = np.meshgrid(np.linspace(*LIM["Cc"], 200), np.linspace(*LIM["dE"], 200)); f = focal_spread(c, e); h = a.contour(c, e, f, levels=[2, 3, 5, 6, 7, 8], colors="#c2c2c2", linewidths=1); a.clabel(h, fmt="%g nm", fontsize=9.5)
m = a.contour(c, e, f, levels=[J["info"]["focal_spread"]], colors="#257de0", linewidths=2.5); a.plot(q["Cc"], q["dE"], "o", color="#f47230", ms=9, mec="white")
a.plot([], [], color="#257de0", lw=2.5, label=f"all pairs that fit the mystery data ({J['info']['focal_spread']:.2f} nm)"); a.plot([], [], "o", color="#f47230", ms=9, mec="white", label="the pair we submit: a best guess"); a.plot([], [], color="#c2c2c2", label="other values of the focal spread")
a.set_xlabel("chromatic aberration Cc (mm)"); a.set_ylabel("energy spread dE (eV, full width)"); a.set_title("Only the focal spread is measured, not Cc and dE"); a.legend(loc="upper center", bbox_to_anchor=(.5, -.09), frameon=False, fontsize=10.5); a.spines[["top", "right"]].set_visible(False)
fig.savefig("fit.png", dpi=100)
