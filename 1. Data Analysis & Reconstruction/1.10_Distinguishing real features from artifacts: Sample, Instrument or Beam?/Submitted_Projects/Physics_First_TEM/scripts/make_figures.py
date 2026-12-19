"""Figures for the README, summary and video (static PNG, light background).

    python scripts/make_figures.py

Palette: reference categorical slots 1-3 (blue #257de0, orange #f47230, aqua #00b894), validated all-pairs; text in
neutral inks; one sequential blue ramp for confusion matrices. Every series is direct-labelled or in a legend.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ORIG = ["sample", "instrument", "beam"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def frames_needed():
    df = pd.read_csv(ROOT / "results" / "frames_needed.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for a, split, title in ((ax[0], "dev", "Dev (30 labelled cases)"),
                            (ax[1], "synthetic held-out", "Held-out synthetic series")):
        series = [("rules", C1, "physics-first rules"), ("logreg", C2, "classifier (synthetic-trained)"),
                  ("rules_plain", C3, "null-test-first rules")]
        last = df[(df.split == split) & (df.n_frames == 5)].set_index("model").final
        order = sorted(last.index, key=lambda m: -last[m])
        ys = {m: last[m] for m in order}
        for i in range(1, len(order)):  # keep end labels >= 6 points apart
            ys[order[i]] = min(ys[order[i]], ys[order[i - 1]] - 6)
        for m, col, lab in series:
            d = df[(df.split == split) & (df.model == m)].sort_values("n_frames")
            a.fill_between(d.n_frames, d.final_lo, d.final_hi, color=col, alpha=0.12, linewidth=0)
            a.plot(d.n_frames, d.final, color=col, lw=2, marker="o", ms=8, mec="white", mew=2)
            a.annotate(lab, (5.12, ys[m]),
                       color=INK, fontsize=8.5, va="center")
        a.axhline(51.2 if split == "dev" else np.nan, color=INK2, lw=1, ls="--")
        if split == "dev":
            a.text(2.02, 52.5, "public baseline (5 frames) 51.2", color=INK2, fontsize=8)
        a.set_title(title, fontsize=10, loc="left")
        a.set_xticks([2, 3, 4, 5])
        a.set_xticklabels(["2\n-75% dose", "3\n-50%", "4\n-25%", "5\n0%"])
        a.set_xlim(1.8, 6.6)
        a.set_xlabel("frames used")
    ax[0].set_ylabel("official score (final), 95% bootstrap CI")
    ax[0].set_ylim(20, 100)
    fig.suptitle("How many frames does a decision need?", x=0.06, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "frames_needed.png", dpi=150)
    plt.close(fig)


def chi2_curves():
    ch = pd.read_csv(ROOT / "results/raw/feat_challenge.csv").set_index("case")
    from sib.io import dev_cases
    lab = {c.case: c.label for c in dev_cases()}
    panels = [("gr", "graphene, 80/200 kV"), ("bio", "apoferritin in ice"), ("sto", "SrTiO3 (crystal)")]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    cols = {"sample": C1, "instrument": C2, "beam": C3}
    for a, (sp, title) in zip(ax, panels):
        for c, l in lab.items():
            if ch.loc[c, "specimen"] != sp:
                continue
            aux = json.loads(ch.loc[c, "aux"])
            y = np.array(aux["chi_trim"], float)
            m = np.array(aux.get("step_mask", [True] * 4), bool)
            x = np.arange(1, 5)
            a.plot(x[m], y[m], color=cols[l], lw=2, marker="o", ms=7, mec="white", mew=1.5, alpha=0.9)
        a.set_yscale("log")
        a.set_xticks([1, 2, 3, 4])
        a.set_xlabel("step (frame k-1 -> k)")
        a.set_title(title, loc="left", fontsize=10)
    ax[0].set_ylabel("Poisson chi2 / px (registered, trimmed)")
    for l, c in cols.items():
        ax[2].plot([], [], color=c, lw=2, marker="o", label=l)
    fig.legend(*ax[2].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper right", ncol=3, bbox_to_anchor=(0.99, 1.0))
    ax[1].set_ylim(bottom=0.6)
    ax[1].text(2, 0.64, "step 2 excluded (declared bio nuisance)", fontsize=7.5, color=INK2, ha="center")
    ax[0].annotate("detector defect\nappears", (3, 37.5), xytext=(1.0, 22), fontsize=9, color=INK,
                   arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    fig.suptitle("Undo the stage move, then ask: are the frames the same specimen up to shot noise?", x=0.06, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "chi2_per_step.png", dpi=150)
    plt.close(fig)


def confusions():
    from sib.io import dev_cases
    dev = {c.case: c for c in dev_cases()}
    rules = pd.read_csv(ROOT / "results/dev_predictions_rules.csv").set_index("case")["origin"]
    from score_dev import baseline_predictions
    base = baseline_predictions(list(dev.values()))
    ag = pd.read_csv(ROOT / "results/agent_traces/claude-sonnet-5-5_medium_v1_r0/summary.csv").set_index("case")["label"]
    sets = [("Public baseline", base), ("Physics-first rules", rules), ("Claude agent (Sonnet 5.5, v1)", ag)]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    for a, (name, pred) in zip(ax, sets):
        M = np.zeros((3, 3), int)
        for c, cs in dev.items():
            M[ORIG.index(cs.label), ORIG.index(pred[c])] += 1
        a.imshow(M, cmap="Blues", vmin=0, vmax=10)
        a.grid(False)
        for i in range(3):
            for j in range(3):
                a.text(j, i, M[i, j], ha="center", va="center", color="white" if M[i, j] > 5 else INK, fontsize=11)
        a.set_xticks(range(3)); a.set_yticks(range(3))
        a.set_xticklabels(ORIG, fontsize=8.5); a.set_yticklabels(ORIG, fontsize=8.5)
        a.set_xlabel("predicted"); a.set_title(name, loc="left", fontsize=10)
        for s in a.spines.values():
            s.set_visible(False)
    ax[0].set_ylabel("true (dev)")
    fig.tight_layout()
    fig.savefig(FIG / "confusion_dev.png", dpi=150)
    plt.close(fig)


def scoreboard():
    rows = json.loads((ROOT / "results" / "scoreboard_dev.json").read_text())
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(rows) + 1.2))
    for i, r in enumerate(rows):
        col = {"baseline": INK2, "rules": C1, "classifier": C2, "agent": C3, "hybrid": C3, "posthoc": INK2}[r["kind"]]
        ax.plot([r["lo"], r["hi"]], [i, i], color=col, lw=2, alpha=0.5, ls=":" if r["kind"] == "posthoc" else "-")
        ax.plot(r["final"], i, "o", color=col if r["kind"] != "posthoc" else "white", ms=8,
                mec=col if r["kind"] == "posthoc" else "white", mew=2)
        ax.text(r["hi"] + 1, i, f"{r['final']:.1f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["name"] for r in rows], fontsize=8.5)
    ax.set_xlim(20, 105)
    ax.set_xlabel("official score (final) on dev, 95% stratified bootstrap CI")
    ax.grid(axis="y", visible=False)
    fig.suptitle("Dev (30 cases). Blue rules, orange classifiers, green Claude agents. All methods except the kit baseline receive the dose.\n* includes the dose principle added after seeing dev errors (optimistic).  ** combination chosen after seeing dev errors (not a candidate).",
                 x=0.01, ha="left", fontsize=8.5, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / "scoreboard_dev.png", dpi=150)
    plt.close(fig)


def scoreboard_video():
    """Seven rows of the scoreboard, large enough to read in the video (slide 5)."""
    rows = {r["name"]: r for r in json.loads((ROOT / "results" / "scoreboard_dev.json").read_text())}
    pick = [("Rules, physics first *", "Our rules (submitted) *", C1),
            ("Claude agent v1 prompt * (Sonnet 5.5, 3 runs identical)", "Claude agent *", C3),
            ("Student CNN, teacher soft labels (P3b, 3 seeds)", "Small neural network", C2),
            ("Logistic, synthetic-trained", "Logistic regression", C2),
            ("Rules, null test first (before dose principle)", "Our rules, no dose rule", C1),
            ("Metadata only, no image *", "Metadata only, no image *", INK2),
            ("Public baseline (kit)", "Public baseline", INK2)]
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    for i, (key, name, col) in enumerate(pick[::-1]):
        r = rows[key]
        ax.plot([r["lo"], r["hi"]], [i, i], color=col, lw=2.5, alpha=0.5)
        ax.plot(r["final"], i, "o", color=col, ms=11, mec="white", mew=2)
        ax.text(r["final"], i + 0.2, f"{r['final']:.0f}", ha="center", fontsize=14, color=INK)
    ax.set_yticks(range(len(pick)))
    ax.set_yticklabels([n for _, n, _ in pick[::-1]], fontsize=14, color=INK)
    ax.set_xlim(20, 102)
    ax.set_ylim(-0.5, len(pick) - 0.3)
    ax.tick_params(axis="x", labelsize=12)
    ax.set_xlabel("official score, 95% bootstrap interval\n* uses the dose rule, added after seeing errors on these cases", fontsize=12, color=INK2)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "scoreboard_video.png", dpi=170)
    plt.close(fig)


def agent_trace():
    """The Claude agent's tool calls and verdict on dev case-011 (from the saved trace)."""
    r = json.loads((ROOT / "results/agent_traces/claude-sonnet-5-5_medium_v2sim_r2_sim/case-011.json").read_text(encoding="utf8"))
    calls, sims = [], []
    for t in r["trace"]:
        if t.get("tool") == "simulate_hypothesis":
            mm = next(v for k, v in t["output"].items() if k.startswith("mismatch"))
            sims.append((t["input"]["hypothesis"].replace("_", " "), t["input"].get("onset"), mm))
        elif "tool" in t:
            calls.append(t["tool"])
    v = r["verdict"]
    half = (len(calls) + 1) // 2
    rows = [("Measure", "\n".join(", ".join(c) for c in (calls[:half], calls[half:]))),
            ("Simulate", "\n".join(f"{h}, frame {o}: mismatch {m[0]:.2f} / {m[1]:.2f}" for h, o, m in sims)),
            ("Decide", f"{v['label']}: {v['artifact_kind']}, onset frame {v['onset_frame']}, confidence {v['confidence']}")]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_axis_off()
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.6)
    ax.text(0.1, 4.3, "Labelled case-011, graphene. True label: instrument. Our rules said sample.", fontsize=13, color=INK2, va="center")
    for i, (h, body) in enumerate(rows):
        y = 2.8 - 1.35 * i
        ax.add_patch(plt.Rectangle((0.1, y), 11.8, 1.15, facecolor="#f2f7fd", edgecolor=C1, lw=1.2))
        ax.text(0.35, y + 0.575, h, fontsize=15, weight="bold", va="center")
        ax.text(2.2, y + 0.575, body, fontsize=14, va="center", linespacing=1.5)
    fig.tight_layout()
    fig.savefig(FIG / "agent_trace.png", dpi=150)
    plt.close(fig)


def decision_tree():
    steps = [("1  Material facts", "UiO-66 -> beam;  Au / Si / SrTiO3 never beam"),
             ("2  Frame of reference", "defect fixed in detector coordinates (hot pixels, column gain) -> instrument"),
             ("3  Undo the stage log", "a different shift fits much better -> instrument (unlogged drift)"),
             ("4  Dose physics", "beam-sensitive, dose >= Dc/2 or above knock-on -> beam (unless a knob signature)"),
             ("5  Null test", "registered frames agree within synthetic sample-only limits -> sample"),
             ("6  Otherwise", "change in a resistant specimen or below damaging dose -> instrument")]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.axis("off")
    for i, (h, t) in enumerate(steps):
        y = 1 - i * 0.165
        ax.add_patch(plt.Rectangle((0.0, y - 0.065), 1.0, 0.13, color="#f3f6fb", ec=C1, lw=1.2))
        ax.text(0.015, y, h, fontsize=10, weight="bold", va="center", color=INK)
        ax.text(0.30, y, t, fontsize=9, va="center", color=INK)
        if i < len(steps) - 1:
            ax.annotate("", (0.15, y - 0.098), (0.15, y - 0.067), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))
    ax.set_xlim(0, 1); ax.set_ylim(1 - 5 * 0.165 - 0.08, 1.08)
    ax.set_title("The microscopist's moves (rules; each answer comes with its reason)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "decision_moves.png", dpi=150)
    plt.close(fig)


def dose_boundary():
    """Bio (apoferritin in ice, 300 kV): where does `beam` start? Simulator detectability (v3) vs labels vs literature."""
    import glob
    import json
    sys.path.insert(0, str(ROOT / "src"))
    from sib.io import dev_cases
    from sib.physics_priors import critical_dose, total_dose
    man = [json.loads(l) for f in glob.glob(str(ROOT / "sim_data" / "v3" / "manifest_w*.jsonl")) for l in open(f)]
    b = pd.DataFrame([m for m in man if "error" not in m and m["specimen"] == "bio"])
    edges = np.geomspace(0.08, 12, 14)
    mid, frac, n = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        g = b[(b.dose_rate >= lo) & (b.dose_rate < hi)]
        if len(g) >= 8:
            mid.append(np.sqrt(lo * hi)); frac.append((g.label == "beam").mean()); n.append(len(g))
    thr = 0.5 * critical_dose("bio", 300) / total_dose(1.0)  # dose rate at which dose = Dc / 2
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(mid, frac, color=C2, lw=2, marker="o", ms=7, mec="white", mew=2)
    ax.annotate("simulator: damage detectable at 5 sigma\n(v3, TEM-view damage model, challenge counts)", (mid[3], frac[3]),
                xytext=(0.105, 0.3), textcoords="data", fontsize=8.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    dev = [c for c in dev_cases() if c.specimen == "bio"]
    for c in dev:
        y = 1.0 if c.label == "beam" else 0.0
        ax.plot(c.dose_rate, y, marker="s" if c.label == "beam" else "D", ms=9, color=C1 if c.label == "beam" else INK2,
                mec="white", mew=1.5, zorder=5, ls="none")
    ax.text(0.27, 0.07, "dev labels: sample / instrument", fontsize=8.5, color=INK2)
    ax.text(1.45, 0.89, "dev labels: beam", fontsize=8.5, color=C1)
    ax.axvline(thr, color=C1, lw=1.2, ls="--")
    ax.text(thr * 1.05, 0.45, f"literature prior:\ndose = Dc/2\n({thr:.2f} e-/A2/s)", fontsize=8.5, color=C1)
    ax.set_xscale("log")
    ax.set_xlim(0.08, 12); ax.set_ylim(-0.08, 1.08)
    ax.set_xlabel("dose rate (e-/A2/s), 4 intervals of 2 s")
    ax.set_ylabel("fraction labelled beam")
    ax.set_title("Apoferritin: simulated damage is detectable at every dose labelled beam", loc="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG / "dose_boundary.png", dpi=150)
    plt.close(fig)


def metadata_beam():
    """The beam class vs metadata alone: every public graphene and apoferritin case (dev labelled, test unlabelled)."""
    from sib.io import load_cases
    from sib.physics_priors import critical_dose, total_dose
    rows = [("test (no label)", None, INK2, "o"), ("sample", "sample", C1, "o"), ("instrument", "instrument", C2, "s"),
            ("beam", "beam", C3, "^")]
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.7), sharey=True)
    for a, sp in zip(ax, ("gr", "bio")):
        cs = [c for c in load_cases() if c.specimen == sp]
        for y, (_, lab, col, mk) in enumerate(rows):
            g = [c for c in cs if (c.label == lab if lab else c.split == "test")]
            x = [c.kV if sp == "gr" else c.dose_rate for c in g]
            # graphene has only two voltages: spread the points vertically so that each case is visible
            dy = np.linspace(-0.26, 0.26, len(g)) if sp == "gr" and len(g) > 1 else np.zeros(len(g))
            a.plot(x, y + dy, mk, ls="none", ms=8, color=col if lab else "white", mec="white" if lab else col, mew=1.2)
        a.set_ylim(-0.6, 3.6)
    ax[0].set_yticks(range(4)); ax[0].set_yticklabels([r[0] for r in rows])
    ax[0].set_xlim(60, 220); ax[0].set_xticks([80, 200])
    ax[0].axvline(86, color=INK2, lw=1.2, ls="--")
    ax[0].text(90, 3.3, "knock-on threshold, ~86 kV", fontsize=8.5, color=INK2)
    ax[0].set_xlabel("accelerating voltage (kV)")
    ax[0].set_title("Graphene: only 80 or 200 kV", loc="left", fontsize=10.5)
    d = sorted(c.dose_rate for c in load_cases() if c.specimen == "bio")
    lo, hi = max((b - a_, (a_, b)) for a_, b in zip(d, d[1:]) if 0.8 < a_ < 1.5)[1]
    ax[1].axvspan(lo, hi, color=GRID, zorder=0)
    ax[1].axvline(0.5 * critical_dose("bio", 300) / total_dose(1.0), color=INK2, lw=1.2, ls="--")
    ax[1].text(lo * 0.95, 3.3, "no case in the grey gap", fontsize=8.5, color=INK2, ha="right")
    ax[1].set_xscale("log"); ax[1].set_xlim(0.2, 8)
    ax[1].set_xticks([0.3, 1, 3]); ax[1].set_xticklabels(["0.3", "1", "3"]); ax[1].minorticks_off()
    ax[1].set_xlabel("dose rate (e\u207b/\u00c5\u00b2/s); dashed: dose = half the critical dose")
    ax[1].set_title("Apoferritin: an empty gap in dose", loc="left", fontsize=10.5)
    for a in ax:
        a.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "metadata_beam.png", dpi=150)
    plt.close(fig)


def distillation():
    """P3b: teacher vs student (soft labels) vs control (true simulated labels), dev final per seed."""
    d = json.loads((ROOT / "results" / "teacher_student.json").read_text())
    st = [d[f"student (teacher soft labels) seed {i}"]["final"] for i in range(3)] + d["single_student_extra_seeds_final"]
    ct = [d[f"student control (true sim labels) seed {i}"]["final"] for i in range(3)]
    rows = [("teacher: logistic on\nphysics features", [d["teacher (logistic, features)"]["final"]], INK2, None),
            ("CNN on true\nsimulated labels", ct, C2, d["student control (true sim labels) mean of 3 seeds"]["final"]),
            ("CNN on teacher\nsoft labels", st, C1, d["student (teacher soft labels) mean of 3 seeds"]["final"])]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    rng = np.random.default_rng(0)
    for i, (lab, v, col, ens) in enumerate(rows):
        y = i + rng.uniform(-0.12, 0.12, len(v))
        ax.plot(v, y, "o", color=col, ms=8, mec="white", mew=1.5, alpha=0.9)
        if ens is not None:
            ax.plot([ens, ens], [i - 0.28, i + 0.28], color=col, lw=2.5)
            ax.text(ens, i + 0.33, f"ensemble {ens:.1f}", ha="center", fontsize=8.5, color=INK)
        else:
            ax.text(v[0], i + 0.33, f"{v[0]:.1f}", ha="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_ylim(-0.5, 2.6); ax.set_xlim(55, 95)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("official score (final) on dev; dots = seeds")
    ax.set_title("Distillation, trained on simulation only (teacher and student both receive the dose)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "distillation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    for f in (decision_tree, chi2_curves, confusions, frames_needed, scoreboard, scoreboard_video, agent_trace, dose_boundary, metadata_beam, distillation):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:
            print("FAILED", f.__name__, repr(e))
