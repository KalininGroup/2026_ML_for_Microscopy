"""Figure and numbers of the trials.

    python figure.py runs/trials_seed1.json runs/trials_seed1_px120.json     # also writes result.png
    python figure.py runs/trials_seed2.json                                  # numbers only
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOOPS = {True: "closed loop", False: "open loop", None: "no action"}
files = [json.load(open(f)) for f in sys.argv[1:]]
for name, rows in zip(sys.argv[1:], files):
    print(name)
    for key, label in LOOPS.items():
        sel = [r for r in rows if r["closed"] is key]
        print("  %-11s: simulator passed %d of %d" % (label, sum(bool(r["ok"]) for r in sel), len(sel)),
              "| agrees with our reading", sum(r["ok"] == r.get("by_readout") for r in sel),
              "| moves", [r.get("moves") for r in sel], "| start", [r.get("start") for r in sel],
              "| final", [r.get("final") for r in sel], "| s", [r.get("seconds") for r in sel])

if len(files) == 2:
    goal = files[0][0]["goal"]                                  # the same in every run
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for r in files[0]:
        if r["closed"] is True:
            ax[0].plot([t["value"] for t in r["trace"]], "-o", ms=3, lw=1, color="C0", alpha=0.7)
    ax[0].axhspan(goal["target"] - goal["tol"], goal["target"] + goal["tol"], color="C2", alpha=0.25,
                  label="goal read from the lab text")
    ax[0].set_xlabel("wheel action"); ax[0].set_ylabel("focus read on the screen (nm)")
    ax[0].set_title("Closed loop, 7 runs: a new reading after every action"); ax[0].legend()
    columns = [(0, True, "closed loop\nuneven wheel"), (0, False, "open loop\nuneven wheel"),
               (1, True, "closed loop\neven wheel"), (1, False, "open loop\neven wheel"), (0, None, "no action")]
    for i, (f, key, _) in enumerate(columns):
        for r in files[f]:
            if r["closed"] is key and r.get("final") is not None:
                ax[1].plot(i + 0.08 * (r["trial"] - 3), abs(r["final"] - goal["target"]), "o" if r["ok"] else "x",
                           color="C2" if r["ok"] else "C3", ms=7)
    ax[1].axhline(goal["tol"], color="k", ls="--", lw=1)
    ax[1].set_yscale("symlog", linthresh=10); ax[1].set_ylim(-1.5, 700)
    ax[1].set_yticks([0, 5, 10, 20, 100, 500]); ax[1].set_yticklabels(["0", "5", "10", "20", "100", "500"])
    ax[1].set_xticks(range(len(columns))); ax[1].set_xticklabels([c[2] for c in columns], fontsize=8)
    ax[1].set_ylabel("|final focus - goal| (nm)")
    ax[1].set_title("o: simulator moved to the next step   x: it did not")
    plt.tight_layout(); plt.savefig("result.png", dpi=130)
