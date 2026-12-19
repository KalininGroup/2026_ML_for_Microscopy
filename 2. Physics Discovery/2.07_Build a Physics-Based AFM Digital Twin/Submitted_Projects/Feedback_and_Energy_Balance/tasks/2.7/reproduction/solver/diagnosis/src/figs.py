import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, cases, devlib
R = devlib.R; F = os.path.join(R, "..", "figs")
# Fig 1: one unseen example line per cause (SIMULATED): trace/retrace height and error channel
fig, ax = plt.subplots(2, 6, figsize=(15, 4.6), sharex=True)
for i, cause in enumerate(cases.CAUSES):
    seed = 900000; c = cases.draw_case(seed, "unseen", cause); h, info = cases.build(c)
    d = np.load(os.path.join(R, "unseen", "table_900000_obs_%s_%d.npz" % (cause, seed)))
    j = 12; x = (np.arange(cases.NX)+0.5)*c["L"]/cases.NX
    ax[0, i].plot(x, d["z_tr"][j]-d["z_tr"][j].mean(), lw=1, label="trace"); ax[0, i].plot(x, d["z_rt"][j]-d["z_rt"][j].mean(), lw=1, label="retrace")
    ax[1, i].plot(x, d["e_tr"][j], lw=1); ax[1, i].plot(x, d["e_rt"][j], lw=1)
    ax[0, i].set_title(cause, fontsize=10); ax[1, i].set_xlabel("x (nm)", fontsize=8)
ax[0, 0].set_ylabel("height (nm)"); ax[1, 0].set_ylabel("error channel (nm)"); ax[0, 0].legend(fontsize=7)
fig.suptitle("SIMULATED unseen scans, one line each, same sample seed; hidden cause as titled", fontsize=10); fig.tight_layout(); fig.savefig(os.path.join(F, "fig1_examples.png"), dpi=130)
# Fig 2: median height error per cause for each arm (unseen, SIMULATED)
e = json.load(open(os.path.join(R, "unseen_eval.json")))
arms = [("do_nothing", "do nothing"), ("slower(a)", "(a) always slower"), ("hand_ideal(b)", "(b) hand rule, idealised"), ("ours", "ours (diagnose, one change)"), ("oracle", "best single change (oracle)")]
fig, ax = plt.subplots(figsize=(9, 3.8)); w = 0.16
for k, (a, lab) in enumerate(arms):
    ax.bar(np.arange(6)+(k-2)*w, [e["arms"][a]["per_cause_median_err"][c] for c in cases.CAUSES], w, label=lab)
ax.set_xticks(range(6)); ax.set_xticklabels(cases.CAUSES); ax.set_yscale("log"); ax.set_ylabel("median height error (nm, log)"); ax.legend(fontsize=7, ncol=2)
ax.set_title("SIMULATED, 240 unseen cases (40 per hidden cause)", fontsize=10); fig.tight_layout(); fig.savefig(os.path.join(F, "fig2_height_error.png"), dpi=130)
print("ok")
