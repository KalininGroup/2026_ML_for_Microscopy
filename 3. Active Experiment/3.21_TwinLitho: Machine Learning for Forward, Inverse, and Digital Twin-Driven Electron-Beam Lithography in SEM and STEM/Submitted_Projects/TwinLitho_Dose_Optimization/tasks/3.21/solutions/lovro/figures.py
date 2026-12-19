import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from bench import PROCESS, SHIFTED, geometry, TwinLitho, plan, calibration_pattern, fit_process
from solver import metrics
S = json.load(open("results/summary.json"))
meths = list(S["Held-out layouts"])
fig, ax = plt.subplots(figsize=(12, 4))
for i, sp in enumerate(S):
    ax.bar(np.arange(len(meths)) + (i - 1) * 0.27, [S[sp][m]["IoU"] for m in meths], 0.27, label=sp)
ax.set(xticks=range(len(meths)), ylabel="mean IoU", ylim=(0, 1.02), title="TwinLitho benchmark (official splits, notebook metrics)")
ax.set_xticklabels(meths, rotation=15); ax.legend(); plt.tight_layout(); plt.savefig("results/iou_bars.png", dpi=110)
# failure analysis: a process-shift case, nominal plan vs closed loop
t = geometry("rings", 101, 80, PROCESS.pitch); ev = TwinLitho(SHIFTED)
d_nom = plan(t, PROCESS)
dc = calibration_pattern(); obs = ev.forward(dc) >= 1; fp = fit_process(PROCESS, dc, obs); d_cl = plan(t, fp)
r_nom, r_cl = ev.forward(d_nom) >= 1, ev.forward(d_cl) >= 1
fig, ax = plt.subplots(2, 4, figsize=(14, 7))
panels = [(t, "target"), (d_nom, "Ours-L dose (nominal model)"), (r_nom, "developed on shifted process\nIoU %.2f" % metrics(r_nom, t, .5)["IoU"]), (r_nom ^ t.astype(bool), "error (XOR)"),
          (obs, "calibration exposure, developed\n(fit: g %.3f core %.2f d(%d,%d))" % (fp.gain, fp.core, fp.dx, fp.dy)), (d_cl, "closed-loop dose (fitted twin)"), (r_cl, "developed on shifted process\nIoU %.2f" % metrics(r_cl, t, .5)["IoU"]), (r_cl ^ t.astype(bool), "error (XOR)")]
for a, (im, ti) in zip(ax.ravel(), panels):
    a.imshow(im, cmap="magma" if "dose" in ti else "gray"); a.set_title(ti, fontsize=9); a.axis("off")
plt.suptitle("Failure analysis: rings/101 under the published process shift (true g 0.87, core 1.35, d(4,0))")
plt.tight_layout(); plt.savefig("results/failure_shift.png", dpi=100)
print("fit", fp)
