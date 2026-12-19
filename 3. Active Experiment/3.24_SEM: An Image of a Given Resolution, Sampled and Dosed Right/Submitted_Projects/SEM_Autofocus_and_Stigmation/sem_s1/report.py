"""Tables and figures for the write-up, from benchmark results.

    python -m sem_s1.report export runs/x.json results/x.csv     # compact per-run CSV (kept in git)
    python -m sem_s1.report summary results/*.csv                # markdown table, held-out split, 95% CIs
    python -m sem_s1.report figures results/ docs/figures        # margin histograms, time vs score
    python -m sem_s1.report timeline docs/figures                # where the time goes (one run, needs harness)
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

TARGET_NM = {"S1-a": 2.0, "S1-b": 4.0, "S1-c": 10.0}
HELD_OUT = 70                       # seeds below this were used for tuning
FIELDS = ["task", "seed", "passed", "resolution_nm", "pixel_nm", "cnr", "time_s", "score", "n_frames",
          "guard", "rate", "current_nA", "dose_e_per_nm2", "warnings"]
E = 1.602176634e-19
DWELL = [6.17202e-08, 1.12484e-07, 2.15573e-07, 4.15472e-07, 8.15123e-07, 1.61247e-06, 3.21145e-06, 6.40912e-06,
         1.28091e-05, 2.56088e-05, 5.12088e-05, 0.000102409, 0.000204809, 0.000409609, 0.000819209, 0.00163841]


def load(path) -> list[dict]:
    p = Path(path)
    if p.suffix == ".json":
        out = []
        for r in json.loads(p.read_text()):
            info = r.get("info") or {}
            row = dict({k: r.get(k) for k in FIELDS[:9]}, **{k: info.get(k) for k in FIELDS[9:]})
            if row["dose_e_per_nm2"] is None and row["rate"] is not None and row["current_nA"] is not None:
                # final-frame dose from current, dwell and pixel (runs made before the field existed)
                row["dose_e_per_nm2"] = row["current_nA"] * 1e-9 * DWELL[int(row["rate"])] / E / row["pixel_nm"] ** 2
            out.append(row)
        return out
    with p.open() as f:
        out = []
        for r in csv.DictReader(f):
            for k in FIELDS[1:]:
                v = r.get(k, "")
                if k == "warnings":
                    continue
                r[k] = (v == "True") if k == "passed" else (float(v) if v not in ("", "None") else None)
            r["seed"] = int(r["seed"])
            out.append(r)
        return out


def export(src, dst):
    rows = sorted(load(src), key=lambda r: (r["task"], r["seed"]))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    print("%d rows -> %s" % (len(rows), dst))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval of a pass rate."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def stats(rows: list[dict]) -> dict:
    import numpy as np
    n, k = len(rows), sum(bool(r["passed"]) for r in rows)
    lo, hi = wilson(k, n)
    res = [r["resolution_nm"] / TARGET_NM[r["task"]] for r in rows]
    return dict(n=n, passed=k, ci=(lo, hi), score=float(np.mean([r["score"] for r in rows])),
                time=float(np.mean([r["time_s"] for r in rows])),
                frames=float(np.mean([r["n_frames"] for r in rows])),
                worst_res=max(res), worst_cnr=min(r["cnr"] for r in rows))


def summary(paths):
    print("| Results | Seeds | Passed | 95% CI pass rate | Mean score | Mean time | Images | Worst res/target | Worst CNR |")
    print("|:--|:--|--:|:--|--:|--:|--:|--:|--:|")
    for p in paths:
        rows = load(p)
        for label, sel in (("tuning", lambda s: s < HELD_OUT), ("held-out", lambda s: s >= HELD_OUT)):
            R = [r for r in rows if sel(r["seed"])]
            if not R:
                continue
            s = stats(R)
            seeds = sorted({r["seed"] for r in R})
            print("| %s | %d–%d (%s) | %d/%d | %.1f–%.1f%% | %.5f | %.3f s | %.2f | %.3f | %.2f |" % (
                Path(p).stem, seeds[0], seeds[-1], label, s["passed"], s["n"], 100 * s["ci"][0], 100 * s["ci"][1],
                s["score"], s["time"], s["frames"], s["worst_res"], s["worst_cnr"]))


def per_task(paths, first_seed=HELD_OUT):
    """Per task: pass count with Wilson interval, worst margins, final-frame dose; and a seed-clustered
    bootstrap interval of the mean score (S1-a and S1-c share every seed, so seeds are the independent unit)."""
    import numpy as np
    print("| Results | Task | Passed | 95% CI pass rate | Worst res/target | Worst CNR | Dose (e/nm²) | Dose (C/cm²) |")
    print("|:--|:--|--:|:--|--:|--:|--:|--:|")
    for p in paths:
        rows = [r for r in load(p) if r["seed"] >= first_seed]
        for t in TARGET_NM:
            R = [r for r in rows if r["task"] == t]
            if not R:
                continue
            s = stats(R)
            dose = float(np.median([r["dose_e_per_nm2"] for r in R if r["dose_e_per_nm2"] is not None] or [np.nan]))
            print("| %s | %s | %d/%d | %.1f–%.1f%% | %.3f | %.2f | %.0f | %.2f |" % (
                Path(p).stem, t, s["passed"], s["n"], 100 * s["ci"][0], 100 * s["ci"][1], s["worst_res"],
                s["worst_cnr"], dose, dose * E * 1e14))
    for p in paths:
        rows = [r for r in load(p) if r["seed"] >= first_seed]
        seeds = sorted({r["seed"] for r in rows})
        by = {sd: [r["score"] for r in rows if r["seed"] == sd] for sd in seeds}
        rng = np.random.default_rng(0)
        boot = [np.mean(sum((by[sd] for sd in rng.choice(seeds, len(seeds))), [])) for _ in range(2000)]
        print("%s: mean score %.5f, seed-clustered bootstrap 95%% CI %.5f–%.5f (%d seeds)" % (
            Path(p).stem, np.mean(sum(by.values(), [])), *np.percentile(boot, [2.5, 97.5]), len(seeds)))


def figures(src_dir, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    src, out = Path(src_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sets = {p.stem: load(p) for p in sorted(src.glob("*.csv"))}
    colors = {"S1-a": "#3b6ea8", "S1-b": "#d08a2e", "S1-c": "#4f9a6a"}

    # 1. How close each held-out run came to the pass limits
    for name, rows in sets.items():
        R = [r for r in rows if r["seed"] >= HELD_OUT]
        if not R:
            continue
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        for t in TARGET_NM:
            X = [r for r in R if r["task"] == t]
            ax[0].hist([r["resolution_nm"] / TARGET_NM[t] for r in X], bins=np.linspace(0, 1.05, 43),
                       alpha=0.75, label=t, color=colors[t])
            ax[1].hist([r["cnr"] / 5.0 for r in X], bins=np.linspace(0.9, 1.6, 36), alpha=0.75, label=t,
                       color=colors[t])
        for a, xl in zip(ax, ("resolution / target (pass below 1)", "CNR / 5 (pass above 1)")):
            a.axvline(1.0, color="k", lw=1)
            a.set_xlabel(xl)
            a.spines[["top", "right"]].set_visible(False)
        ax[0].set_ylabel("runs")
        ax[0].legend(frameon=False)
        fig.suptitle("%s, held-out seeds %d–199: margin to the pass limits" % (name, HELD_OUT), fontsize=10)
        fig.tight_layout()
        fig.savefig(out / ("margins_%s.png" % name), dpi=150)
        plt.close(fig)

    # 2. Time versus score, every controller and profile (all seeds each was run on)
    fig, ax = plt.subplots(figsize=(6, 4))
    placed = []
    for name, rows in sets.items():
        s = stats(rows)
        ax.scatter(s["time"], s["score"], s=40, color="#333" if "adaptive" in name else "#999", zorder=3)
        near = sum(abs(s["time"] - t) < 0.05 and abs(s["score"] - y) < 0.002 for t, y in placed)
        placed.append((s["time"], s["score"]))
        ax.annotate("%s\n%d/%d passed" % (name, s["passed"], s["n"]), (s["time"], s["score"]),
                    textcoords="offset points", xytext=(6, 4 - 26 * near), fontsize=8)
    t = np.linspace(0.9, 2.1, 50)
    ax.plot(t, 1 / (1 + t / 60), color="#bbb", lw=1, zorder=1, label="score if every run passes")
    ax.set_xlabel("mean simulated acquisition time (s)")
    ax.set_ylabel("mean score")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "time_vs_score.png", dpi=150)
    plt.close(fig)
    print("figures ->", out)


def timeline(out_dir, task="S1-c", seed=0, instrument=None):
    """Stacked bar of simulated time per pipeline step for one run."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "MLM3_Challenges"))
    from mlm3.sem import open_session
    from sem_s1.solvers import rose_adaptive
    s = open_session(task, seed=seed, prefer="harness")
    rose_adaptive.solve(s.twin, task, instrument=instrument)
    log = [e for e in s.sem.log if isinstance(e[0], float)]
    start = next(i for i in range(1, len(log)) if log[i][0] < log[i - 1][0])     # clock reset at session start
    log = log[start:]
    steps, prev, n_acq = {}, 0.0, 0
    for t, what in log:
        if what.startswith("acquire"):
            n_acq += 1
            key = "final frame" if "512x384" not in what else "focus images"
        elif what.startswith("wd"):
            key = "WD moves"
        elif what.startswith("stig"):
            key = "stigmator"
        elif what.startswith("condenser"):
            key = "current change"
        else:
            key = "other"
        steps[key] = steps.get(key, 0.0) + t - prev
        prev = t
    fig, ax = plt.subplots(figsize=(7, 1.8))
    left = 0.0
    for (k, v), c in zip(steps.items(), plt.cm.tab10.colors):
        ax.barh(0, v, left=left, color=c, label="%s %.2f s" % (k, v))
        left += v
    ax.set_yticks([])
    ax.set_title("%s seed %d: %.2f s of simulated time" % (task, seed, left), fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.35))
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(out_dir) / "timeline.png", dpi=150, bbox_inches="tight")
    print({k: round(v, 3) for k, v in steps.items()}, "total %.3f s" % left)


def pipeline(out_dir):
    """Box-and-arrow figure of the controller's steps (for the PDF report)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    steps = [("Coarse focus", "2 images\nWD ±6 µm\nfit defocus"),
             ("Fine focus", "2 images\nWD ±0.6 µm\nfit defocus +\nastigmatism"),
             ("Stigmator", "cancel fitted\nastigmatism"),
             ("Dose plan", "n = (5·margin/K)²\nfastest rate with\nI ≤ I_max"),
             ("Set current", "AP_IPROBE\nread back\ncorrect focus"),
             ("Final frame", "pixel =\ntarget / 2.4")]
    fig, ax = plt.subplots(figsize=(11, 2.6))
    ax.set_xlim(0, 6 * 1.8)
    ax.set_ylim(-1.45, 1.05)
    ax.axis("off")
    for i, (title, body) in enumerate(steps):
        x = i * 1.8 + 0.1
        ax.add_patch(FancyBboxPatch((x, -0.55), 1.5, 1.4, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="#eef3f9", ec="#3b6ea8", lw=1.2))
        ax.text(x + 0.75, 0.6, title, ha="center", va="center", fontsize=10, weight="bold")
        ax.text(x + 0.75, -0.02, body, ha="center", va="center", fontsize=8.5, linespacing=1.3)
        if i:
            ax.add_patch(FancyArrowPatch((x - 0.2, 0.15), (x, 0.15), arrowstyle="-|>", mutation_scale=12))
    gx = 1.8 + 0.1
    ax.add_patch(FancyBboxPatch((gx - 0.05, -1.42), 1.6, 0.55, boxstyle="round,pad=0.02", fc="#fdf3e6",
                                ec="#d08a2e", lw=1.0))
    ax.text(gx + 0.75, -1.15, "guard: 2 more images\nif the fit looks unreliable", ha="center", va="center",
            fontsize=8)
    ax.add_patch(FancyArrowPatch((gx + 0.55, -0.57), (gx + 0.55, -0.85), arrowstyle="-|>", mutation_scale=10,
                                 color="#d08a2e"))
    ax.add_patch(FancyArrowPatch((gx + 1.55, -1.15), (gx + 2.25, -0.57), arrowstyle="-|>", mutation_scale=10,
                                 color="#d08a2e", connectionstyle="arc3,rad=0.25"))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(out_dir) / "pipeline.png", dpi=160, bbox_inches="tight")


def overview(out_dir, cap=None):
    """Two-pager schematic (docs/figures/make_schematic.py, light theme): stages with recorded panels, profiles, results."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "figures"))
    from make_schematic import draw, load_cap
    fig = draw("light", None, load_cap(cap))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(out_dir) / "overview.png", dpi=170, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"export": lambda: export(*args), "summary": lambda: summary(args), "per_task": lambda: per_task(args),
     "figures": lambda: figures(*args), "timeline": lambda: timeline(*args), "pipeline": lambda: pipeline(*args), "overview": lambda: overview(*args)}[cmd]()
