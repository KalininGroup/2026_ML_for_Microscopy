"""Figure (seeds 201-206) and summary numbers, also of the blind seeds 301-303, from the saved scores in results/."""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np



def load(group):
    return {d: [json.load(open(f)) for f in sorted(glob.glob("results/score_%s_seed%d*.json" % (d, group)))]
            for d in ("chosen60", "random60", "default37")}


runs = load(2)
ours = runs["chosen60"]
keys = ours[0]["keys"]
style = {"drawing": ("#9a9a9a", "s", "design drawing, no image"),
         "default37": ("#d9822b", "^", "same fit, organisers' 37 settings"),
         "random60": ("#6a9f58", "D", "same fit, 60 random settings"),
         "chosen60": ("#1f5fa8", "o", "same fit, 60 chosen settings (ours)")}
err = {d: np.abs([r["err_over_prior"] for r in v]) for d, v in runs.items()}
err["drawing"] = np.abs([r["drawing_err_over_prior"] for r in ours])
tot = {d: np.array([r["total"] for r in v]) for d, v in runs.items()}
tot["drawing"] = np.array([r["drawing_total"] for r in ours])

fig, ax = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw=dict(width_ratios=[3, 1]))
x = np.arange(len(keys))
for j, (d, (c, m, lab)) in enumerate(style.items()):
    for i, row in enumerate(err[d]):
        ax[0].plot(x - 0.3 + 0.2 * j, np.maximum(row, 1e-5), m, color=c, ms=3.5, alpha=0.8, label=lab if i == 0 else None)
ax[0].plot(x + 0.3, np.median([r["sigma_over_prior"] for r in ours], 0), "_", color="k", ms=10, mew=2,
           label="1 sigma that we report (median)")
ax[0].set_yscale("log")
ax[0].set_xticks(x)
ax[0].set_xticklabels([k.replace("_lens", "").replace("image_deflector", "img_defl").replace("_mT_per_unit", "")
                       .replace("_mm", "").replace("_deg", "").replace(".", "\n") for k in keys], rotation=90, fontsize=8)
ax[0].set_ylabel("|error| / prior sigma (1 = no better than the drawing)")
ax[0].set_title("Error of the 18 hidden parameters, %d simulated columns" % len(ours), fontsize=10)
ax[0].legend(fontsize=8, loc="upper left", ncol=3)
ax[0].set_ylim(5e-6, 60)
for j, (d, (c, m, lab)) in enumerate(style.items()):
    ax[1].bar(j, tot[d].mean(), color=c)
    ax[1].plot([j] * len(tot[d]), tot[d], "k.", ms=4)
    ax[1].text(j, max(tot[d].max(), tot[d].mean()) + 0.02, "%.3f" % tot[d].mean(), ha="center", fontsize=9)
ax[1].set_xticks(range(4))
ax[1].set_xticklabels(["drawing", "37\ndefault", "60\nrandom", "60\nchosen"], fontsize=9)
ax[1].set_ylim(0, 1.1)
ax[1].set_ylabel("score of the kit (1 = perfect)")
ax[1].set_title("Score (dots: single columns)", fontsize=10)
plt.tight_layout()
plt.savefig("result.png", dpi=130)


def summary(runs):
    for d in style:
        v = runs["chosen60" if d == "drawing" else d]
        if not v:
            continue
        s = np.array([r["drawing_total" if d == "drawing" else "total"] for r in v])
        e = np.abs([r["drawing_err_over_prior" if d == "drawing" else "err_over_prior"] for r in v])
        print("%-10s %d columns: score %.3f (%.3f-%.3f), |error|/prior median %.4f max %.3f" % (
            d, len(s), s.mean(), s.min(), s.max(), np.median(e), e.max()))
        if d != "drawing":
            z = np.abs([r["z"] for r in v if not r["rejected"]])
            print("           fits rejected: %d; inside 1 sigma %d, inside 2 sigma %d of %d; rms error/sigma %.2f; "
                  "starts not reaching the solution: %d of %d; usable images %s" % (
                      sum(r["rejected"] for r in v), (z < 1).sum(), (z < 2).sum(), z.size, np.sqrt((z ** 2).mean()),
                      sum(q["chi2"] > 3 for r in v for q in r["starts"]), sum(len(r["starts"]) for r in v),
                      [r["usable"] for r in v]))


summary(runs)
print("blind seeds 301-303, after the pixel error was corrected:")
summary(load(3))
