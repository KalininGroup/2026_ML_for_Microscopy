import sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/home/claude/mlm3")
from mlm3.column_oracle import ColumnOracle
from mlm3.column_oracle.score import score

# --- settings ---
SEEDS = [3, 5]
RUNS = "results/L1_%d.json"
OUT = "figures/fig1_errors.png"
COLORS = ["#2a6fdb", "#e07b1a"]

# --- score each seed against its practice truth ---
fig, ax = plt.subplots(figsize=(10, 5.2))
names = None
summary = {}
for i, seed in enumerate(SEEDS):
    sub = json.load(open(RUNS % seed))
    col = ColumnOracle("L1", seed)
    res = score(sub, col.truth(), col.public_nominal)
    nom = {"estimates": {el: {k: [v.get(k, 0.0) if k != "gain" else 1.0, 1.0] for k in ks}
                         for el, ks in col.truth().items() for v in [col.public_nominal[el]]}}
    res0 = score(nom, col.truth(), col.public_nominal)
    summary[seed] = dict(total=res["total"], accuracy=res["accuracy"], interval=res["interval"],
                         nominal_accuracy=res0["accuracy"])
    names = [r["parameter"] for r in res["rows"]]
    err = np.array([abs(r["error"]) / r["prior_sigma"] for r in res["rows"]])
    err0 = np.array([abs(r0["error"]) / r0["prior_sigma"] for r0 in res0["rows"]])
    y = np.arange(len(names))
    ax.barh(y + (i - 0.5) * 0.38, err, height=0.36, color=COLORS[i],
            label=("seed %d: fit failed, public-design fallback (score %.2f)" if sub.get("note") else "seed %d fit (score %.2f)") % (seed, res["total"]))
    ax.scatter(err0, y + (i - 0.5) * 0.38, s=12, color="#444444", zorder=3,
               label="public design (no fit)" if i == 0 else None)
ax.set_yticks(np.arange(len(names)))
ax.set_yticklabels([n.replace("_lens", "").replace("image_deflector_", "ID ") for n in names], fontsize=8)
ax.axvline(1.0, color="#999999", lw=1, ls="--")
ax.set_xlabel("|error| / prior sigma   (accuracy = 1 - this, floored at 0)")
ax.set_title("Challenge 2.4, L1: hidden projection-system parameters on practice seeds")
ax.legend(fontsize=8, loc="lower right")
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(OUT, dpi=150)
json.dump(summary, open("results/summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
