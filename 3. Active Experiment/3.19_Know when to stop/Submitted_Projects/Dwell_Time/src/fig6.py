import numpy as np, cv2, matplotlib, json
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from skimage.filters import threshold_otsu
from v3lib import *
import controller as C
U = dev_units(); IDX = C.index(U); by = {u["roi"]: u for u in U}
S = "../michack3-reliable-sem/data/processed"; Dd = "extra/dev/processed"
PX = {"Detail": 0.0192308, "Overview": 0.104167}
def img(u, view):
    base = S if u["inst"] == "Helios" and u["voltage"] == 10000 else Dd
    return np.load(f"{base}/images/{u['src']}__{view}.npy"), np.load(f"{base}/labels/{u['src']}.npy")
def predmask(im, kind, s):
    a = im.astype(np.float32); lo, hi = np.percentile(a, [1, 99]); a = np.clip((a - lo) / (hi - lo), 0, 1)
    sm = cv2.GaussianBlur(a, (0, 0), s / PX[kind]); return sm < threshold_otsu(sm)
def models(u, double):
    tr = [x for x in U if x["specimen"] != u["specimen"] and (not double or x["inst"] != u["inst"])]
    return fit_estimators(tr)
cases = [("Gate passes on the cheap image: stop", ["Helios_Q980_0h_WC_Detail_Vilella_10kV"], ["bse_low"], False),
         ("Gate fails at 10 kV; high dwell passes: stop", ["Helios_Q980_9h_AC_Detail_Nital_10kV"] * 2, ["bse_low", "bse_high"], False),
         ("Gate fails at 5 kV; cheap image at 20 kV passes: stop", ["Helios_Q980_0h_WC_Overview_Nital_5kV", "Helios_Q980_0h_WC_Overview_Nital_20kV"], ["bse_low", "bse_low"], True),
         ("Gate fails at 10 kV, also after dwell: abstain (same region)", ["Helios_Q980_0h_WC_Overview_Nital_10kV"] * 2, ["bse_low", "bse_high"], False)]
fig, axs = plt.subplots(4, 3, figsize=(13, 17.5), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
for i, (title, rois, views, double) in enumerate(cases):
    u0 = by[rois[0]]; E, m = models(u0, double)
    texts = []
    for j in range(2):
        ax = axs[i, j]; ax.axis("off")
        if j >= len(rois) or (j == 1 and rois[1] == rois[0] and views[1] == views[0]):
            continue
        u = by[rois[j]]; v = views[j]; im, lab = img(u, v)
        key = "low" if v == "bse_low" else "high"; s = m["sigma_low"] if key == "low" else m["sigma_high"]
        pm = predmask(im, u["kind"], s)
        ax.imshow(im, cmap="gray"); ax.contour(lab, [.5], colors="#ee2fac", linewidths=0.9); ax.contour(pm, [.5], colors="#00b894", linewidths=0.9)
        est = E["low_E1v"](u) if key == "low" else E["high_H1"](u); w = width(u, key, s) * 100
        ok = C.accept(u, key, s, est)
        ax.set_title(f"{u['voltage']//1000} kV, {'cheap (low dwell)' if key=='low' else 'high dwell'}\nbracket {w:.1f} pp -> {'PASS' if ok else 'FAIL'}; estimate {est*100:.1f}%", fontsize=10)
        texts.append((u, key, est, w, ok))
    r = C.control(by[rois[0]], E, m, IDX, allow_kv=double)
    ax = axs[i, 2]; ax.axis("off")
    ref = by[rois[0]]["ref"] * 100
    lines = [title, "", "Decision trace:", "  " + " > ".join(r["trace"]), "",
             f"Reported: {'%.1f %%' % (r['est']*100) if r['accepted'] else 'not determinable'}",
             f"Expert reference: {ref:.1f} %", f"Cheap-image error if accepted anyway: {abs(E['low_E1v'](by[rois[0]])*100-ref):.1f} pp",
             f"Cost: {r['cost']:.1f} x one cheap image"]
    ax.text(0, 0.95, "\n".join(lines), va="top", fontsize=10.5, family="DejaVu Sans", color="#1f1f1f")
fig.text(0.01, 0.005, "Magenta: expert carbide outline. Green: two-class carbide estimate. Bracket = two-class minus darkest-of-three fraction; PASS if <= 10 pp and estimate within 10-70 %. "
         "Models fitted without the test specimen (and, for the voltage case, without the test instrument).", fontsize=8.5, color="#6b6b6b", wrap=True)
plt.tight_layout(rect=(0, 0.015, 1, 1)); plt.savefig("figs/fig6_decision_traces.png", dpi=110)
