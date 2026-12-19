"""Figure 14: which metric notices which fault. Reads results/ablation.json."""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
J = json.load(open("results/ablation.json"))["who"]; R = [("Q", "Quality score Q"), ("Feedback blur", "Blur"), ("Sharpness, both directions", "Sharpness, both directions"), ("Warnings", "Warnings"), ("All four together", "All together")]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial"], "savefig.dpi": 220}); fig, ax = plt.subplots(figsize=(10, 2.6)); ax.axis("off"); ax.set(xlim=(-3.1, 7), ylim=(5.35, -.75))
for j, n in enumerate(("Blunt tip", "Double tip", "Slow\nfeedback", "High noise", "Stripes", "Damaged\nlines", "Smoothed\ndata")): ax.text(j + .5, -.1, n, ha="center", va="bottom", fontsize=10.5, fontweight="bold")
for i, (k, t) in enumerate(R):
    y = i + .2 * (i == 4); last = "bold" if i == 4 else "normal"; ax.text(-3.1, y + .5, t, va="center", fontsize=11, fontweight=last)
    for j, v in enumerate(J[k]): ax.add_patch(plt.Rectangle((j + .04, y + .06), .92, .88, fc="#9be39b" if v >= 34 else "#ffef8a" if v >= 20 else "white", ec="#555", lw=.8)); ax.text(j + .5, y + .52, v, ha="center", va="center", fontsize=12, fontweight=last, color="#191919" if v else "#999")
fig.savefig("figures/14_four_checks.png", bbox_inches="tight", pad_inches=.03)
