# Tables and figures from the paired evaluations: completion and damage with 95% intervals,
# paired tests against each baseline, the exposure trade-off, and how well the controller's own
# forecast of its success probability matches what happened.
import json
import pathlib
import numpy as np
import matplotlib
from scipy.stats import binomtest
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --- settings ---
RES = "results"
FIG = "figures"
DPI = 150
TASKS = ["trimer", "periodic_trimer", "islands"]
SWEEP = ["trimer_lam0", "trimer_lam0.002", "trimer_lam0.01", "trimer_lam0.03"]
NAMES = {"policy": "Bellman (ours)", "planner": "graph planner", "dose_aware": "dose-aware",
         "greedy": "greedy", "random": "random"}
COLORS = {"policy": "#2a6fdb", "planner": "#7a5195", "dose_aware": "#2e9d5b", "greedy": "#e07b28",
          "random": "#9a9a9a"}
INK = "#222222"

pathlib.Path(FIG).mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#9a9a9a"})
table = {}
for task in TASKS:
    path = pathlib.Path(RES, "report_" + task + ".json")
    if not path.exists():
        continue
    rep = json.load(open(path))
    ev = json.load(open(pathlib.Path(RES, "eval_" + task + ".json")))
    rows = {}
    ours = [bool(e["metrics"]["exact_completion"]) for e in rep["runs"]["policy"]]
    for name, eps in rep["runs"].items():
        ok = [bool(e["metrics"]["exact_completion"]) for e in eps]
        dmg = [e["metrics"]["damage_events"] > 0 for e in eps]
        n = len(ok)
        ci = binomtest(int(sum(ok)), n).proportion_ci(0.95, method="wilson")
        # paired exact (McNemar) test against our controller on the same starts and streams
        b = sum(1 for a_, c_ in zip(ours, ok) if a_ and not c_)
        c = sum(1 for a_, c_ in zip(ours, ok) if c_ and not a_)
        p = binomtest(b, b + c).pvalue if b + c > 0 else 1.0
        rows[name] = {"n": n, "completion": float(np.mean(ok)), "ci95": [ci.low, ci.high],
                      "damage": float(np.mean(dmg)),
                      "exposure": float(np.mean([e["metrics"]["exposure"] for e in eps])),
                      "actions": float(np.mean([e["metrics"]["actions"] for e in eps])),
                      "accuracy_pct": float(np.mean([e["metrics"]["accuracy_pct"] for e in eps])),
                      "ours_only": b, "them_only": c, "mcnemar_p": float(p)}
    table[task] = {"rows": rows, "predicted_value_at_start": ev.get("predicted_value_at_start"),
                   "distinct_starts": rep["summaries"]["policy"]["distinct_starts"]}
    print(task, "(predicted P(success) at start %.3f)" % (ev.get("predicted_value_at_start") or 0))
    for name, r in rows.items():
        print("  %-14s completion %.3f [%.2f, %.2f]  damage %.3f  exposure %5.2f  actions %4.2f"
              "  paired: ours-only %3d, them-only %3d, p = %.3g"
              % (NAMES[name], r["completion"], r["ci95"][0], r["ci95"][1], r["damage"], r["exposure"],
                 r["actions"], r["ours_only"], r["them_only"], r["mcnemar_p"]))

sweep = {}
for tag in SWEEP:
    path = pathlib.Path(RES, "eval_" + tag + ".json")
    if path.exists():
        e = json.load(open(path))
        sweep[tag] = {"lambda": e["lambda_exposure"], **e["summary"]["policy"],
                      "predicted": e.get("predicted_value_at_start")}
json.dump({"tasks": table, "sweep": sweep}, open(RES + "/summary.json", "w"), indent=1)

# --- figure 1: completion with 95% intervals, per task and controller ---
tasks = [t for t in TASKS if t in table]
fig, axes = plt.subplots(1, len(tasks), figsize=(3.6 * len(tasks), 3.4), sharey=True)
axes = np.atleast_1d(axes)
for ax, task in zip(axes, tasks):
    rows = table[task]["rows"]
    order = [k for k in ("policy", "planner", "dose_aware", "greedy", "random") if k in rows]
    for i, k in enumerate(order):
        r = rows[k]
        ax.bar(i, r["completion"], color=COLORS[k], width=0.65)
        ax.plot([i, i], r["ci95"], color=INK, lw=1)
        ax.text(i, r["ci95"][1] + 0.02, "%.2f" % r["completion"], ha="center", fontsize=7.5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([NAMES[k] for k in order], rotation=30, ha="right")
    ax.set_title("%s (%d episodes)" % (task.replace("_", " "), rows["policy"]["n"]), fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("exact completion (95% Wilson interval)")
fig.tight_layout()
fig.savefig(FIG + "/fig1_completion.png", dpi=DPI)
plt.close(fig)

# --- figure 2: completion against exposure on the trimer, with the lambda sweep ---
if "trimer" in table:
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for k, r in table["trimer"]["rows"].items():
        if k == "policy" or k == "random":
            continue
        ax.plot(r["exposure"], r["completion"], "s", color=COLORS[k], ms=8, label=NAMES[k])
    pts = sorted(sweep.values(), key=lambda v: v["lambda"])
    ax.plot([v["exposure"] for v in pts], [v["completion"] for v in pts], "o-", color=COLORS["policy"],
            ms=6, label="Bellman (ours), exposure price 0 to 0.03")
    ax.set_xlabel("mean exposure per episode (units)")
    ax.set_ylabel("exact completion")
    ax.set_title("Bent trimer, 200 paired episodes", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG + "/fig2_tradeoff.png", dpi=DPI)
    plt.close(fig)

# --- figure 3: the controller's forecast against what happened ---
fig, ax = plt.subplots(figsize=(3.8, 3.6))
pts = []
for task in tasks:
    pv = table[task]["predicted_value_at_start"]
    if pv is not None:
        pts.append((task.replace("_", " "), pv, table[task]["rows"]["policy"]["completion"],
                    table[task]["rows"]["policy"]["ci95"]))
# only small exposure prices: with larger ones the value is no longer a probability
if "trimer_lam0" in sweep:
    tr = json.load(open(RES + "/report_trimer_lam0.json"))["runs"]["policy"]
    ok = [bool(e["metrics"]["exact_completion"]) for e in tr]
    ci = binomtest(int(sum(ok)), len(ok)).proportion_ci(0.95, method="wilson")
    pts.append(("bent trimer", sweep["trimer_lam0"]["predicted"], float(np.mean(ok)), [ci.low, ci.high]))
offsets = {"bent trimer": (6, -12), "periodic trimer": (-80, 6), "islands": (-50, -4)}
for label, pv, obs, ci in pts:
    ax.plot(pv, obs, "o", color=COLORS["policy"])
    if ci:
        ax.plot([pv, pv], ci, color=COLORS["policy"], lw=1)
    ax.annotate(label, (pv, obs), fontsize=7.5, xytext=offsets.get(label, (4, 3)),
                textcoords="offset points")
ax.plot([0.8, 1], [0.8, 1], color="#9a9a9a", ls="--", lw=1)
ax.set_xlim(0.85, 1.0)
ax.set_ylim(0.85, 1.0)
ax.set_xlabel("forecast P(success) at the start (value function)")
ax.set_ylabel("observed completion")
ax.set_title("The controller knows its odds", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG + "/fig3_forecast.png", dpi=DPI)
plt.close(fig)
print("figures written")
