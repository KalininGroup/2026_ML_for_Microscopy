"""E14: error against coverage for the fast BSE image, with accept thresholds taken from the
training specimens only (post hoc description).

Choices fixed before this was run: logs/e14_choices_before_run.md.

For each fold, t_k is the k-th smallest score among its 8 cross-fitted training fields; held-out
fields with score <= t_k are accepted. Scores: (a) predicted error of the frozen E3 risk model,
(b) the same refitted per seed (D2), (c) range of the three trainings' fractions (E12's score).
Reads saved CSV and JSON files only; runs no segmentation model.

    python scripts/e14_training_thresholds.py          # writes results/e14_training_thresholds/
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ours import reliability as rel  # noqa: E402

OUT = Path("results/e14_training_thresholds")
CHOICES = Path("logs/e14_choices_before_run.md")
TOL = 5.0
FOLDS = ("outer_AsCast", "outer_Q980_0h_WC", "outer_Q980_9h_AC")
E3 = {0: Path("results/e3"), 1: Path("results/e3_seed1"), 2: Path("results/e3_seed2")}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fitted_scores(e3_dir: Path, seed: int) -> dict:
    """fold -> (training rows, held-out rows), each row {roi, specimen, score, error}."""
    models = json.loads((e3_dir / "risk_models.json").read_text(encoding="utf-8"))["folds"]
    calib = [r for r in read_csv(e3_dir / "calibration.csv") if r["state"] == "bse_low"]
    held = [r for r in read_csv(e3_dir / "heldout.csv") if r["state"] == "bse_low" and int(r["seed"]) == seed]
    out = {}
    for fold in FOLDS:
        chosen = models[fold]["states"]["bse_low"]["chosen"]
        feats = tuple(chosen["model"]["features"])
        rows = [r for r in calib if r["fold"] == fold]
        y = np.array([float(r["error_pp"]) for r in rows])
        table = {f: np.array([float(r[f]) for r in rows]) for f in feats}
        if len(rows) != 8:
            raise SystemExit(f"{fold}: {len(rows)} training rows")
        train = []
        for i, r in enumerate(rows):
            keep = np.arange(8) != i
            m = rel.fit_model({f: c[keep] for f, c in table.items()}, y[keep], feats)
            train.append({"roi": r["roi"], "specimen": r["calibration_specimen"],
                          "score": m.predict({f: c[i] for f, c in table.items()}), "error": y[i]})
        loo = float(np.mean([abs(t["score"] - t["error"]) for t in train]))
        if abs(loo - chosen["loo_score_pp"]) > 1e-9:
            raise SystemExit(f"{e3_dir} {fold}: leave-one-out score {loo} differs from the saved one")
        test = [{"roi": r["roi"], "specimen": r["held_out_specimen"], "score": float(r["predicted_error_chosen_pp"]),
                 "error": float(r["error_pp"])} for r in held if r["fold"] == fold]
        out[fold] = (train, test)
    return out


def range_scores() -> dict:
    def collect(name, specimen_key, pick):
        acc = {}
        for k, d in E3.items():
            for r in read_csv(d / name):
                if r["state"] == "bse_low" and pick(r, k):
                    a = acc.setdefault((r["fold"], r["roi"]), {"specimen": r[specimen_key], "f": {},
                                                               "ref": float(r["reference_fraction"])})
                    a["f"][k] = float(r["estimate"])
        return acc

    train = collect("calibration.csv", "calibration_specimen", lambda r, k: True)
    test = collect("heldout.csv", "held_out_specimen", lambda r, k: int(r["seed"]) == k)

    def rows(acc, fold):
        out = []
        for (f, roi), a in acc.items():
            if f == fold:
                v = [a["f"][k] for k in (0, 1, 2)]
                out.append({"roi": roi, "specimen": a["specimen"], "score": (max(v) - min(v)) * 100,
                            "error": abs(float(np.mean(v)) - a["ref"]) * 100})
        return out

    return {fold: (rows(train, fold), rows(test, fold)) for fold in FOLDS}


def training_safe(train) -> float:
    """Largest training score t with no training field of score <= t more than 5 pp off."""
    best = -np.inf
    for t in sorted({r["score"] for r in train}):
        if any(r["error"] > TOL for r in train if r["score"] <= t):
            break
        best = t
    return best


def evaluate(data, thresholds) -> dict:
    acc = [r for f in FOLDS for r in data[f][1] if r["score"] <= thresholds[f]]
    n = sum(len(data[f][1]) for f in FOLDS)
    if n != 12:
        raise SystemExit(f"{n} held-out fields")
    by = {}
    for r in acc:
        by.setdefault(r["specimen"], []).append(r["error"])
    n_train = sum(len(data[f][0]) for f in FOLDS)
    acc_train = [r for f in FOLDS for r in data[f][0] if r["score"] <= thresholds[f]]
    return {"accepted": len(acc), "wrong": sum(r["error"] > TOL for r in acc),
            "error_macro": float(np.mean([np.mean(v) for v in by.values()])) if acc else None,
            "error_plain": float(np.mean([r["error"] for r in acc])) if acc else None,
            "train_accepted": len(acc_train), "train_wrong": sum(r["error"] > TOL for r in acc_train),
            "n_train": n_train,
            "wrong_fields": "; ".join(r["roi"] for r in acc if r["error"] > TOL),
            "thresholds": [thresholds[f] for f in FOLDS]}


def main():
    sets = {
        "(a) primary risk models, seed 0": (fitted_scores(E3[0], 0), 5.0),
        "(a) primary risk models, seed 1": (fitted_scores(E3[0], 1), 5.0),
        "(a) primary risk models, seed 2": (fitted_scores(E3[0], 2), 5.0),
        "(b) refitted per seed (D2), seed 1": (fitted_scores(E3[1], 1), 5.0),
        "(b) refitted per seed (D2), seed 2": (fitted_scores(E3[2], 2), 5.0),
        "(c) range of three trainings": (range_scores(), 2.5),
    }
    rows = []
    for name, (data, fixed) in sets.items():
        for k in range(1, 9):
            t = {f: sorted(r["score"] for r in data[f][0])[k - 1] for f in FOLDS}
            rows.append({"score": name, "point": f"k={k}", **evaluate(data, t)})
        rows.append({"score": name, "point": "training-safe",
                     **evaluate(data, {f: training_safe(data[f][0]) for f in FOLDS})})
        rows.append({"score": name, "point": f"fixed {fixed:g} pp", **evaluate(data, dict.fromkeys(FOLDS, fixed))})

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["score", "point", "training_accepted_of_24", "training_wrong", "accepted_of_12", "wrong_accepts",
                    "error_accepted_pp_summarize", "error_accepted_pp_plain", "wrong_fields",
                    *(f"threshold_{x}" for x in FOLDS)])
        for r in rows:
            w.writerow([r["score"], r["point"], r["train_accepted"], r["train_wrong"], r["accepted"], r["wrong"],
                        r["error_macro"], r["error_plain"], r["wrong_fields"], *r["thresholds"]])

    def fmt(x):
        return "n/a" if x is None else f"{x:.2f}"

    def tfmt(x):
        return "accept none" if x == -np.inf else f"{x:.2f}"

    L = ["# E14: error against coverage, thresholds from the training specimens only (post hoc)", "",
         f"Choices: `{CHOICES.as_posix()}` (sha256 {hashlib.sha256(CHOICES.read_bytes()).hexdigest()}). "
         f"Run {dt.datetime.now().astimezone().isoformat(timespec='seconds')}.", "",
         "Fast BSE image only; accept or abstain. Training fields: 8 cross-fitted fields per fold, 24 rows in all. "
         "Error: starter `summarize()` weighting, over accepted fields.", ""]
    for name in sets:
        L += [f"## {name}", "",
              "| Point | Training fields accepted | Wrong in training | Held-out accepted | Wrong accepts | of accepted "
              "| Error, accepted (pp) | Thresholds (pp), as-cast / 0h / 9h fold |", "|---|---|---|---|---|---|---|---|"]
        for r in (r for r in rows if r["score"] == name):
            share = f"{r['wrong']}/{r['accepted']}" if r["accepted"] else "n/a"
            L.append(f"| {r['point']} | {r['train_accepted']}/24 | {r['train_wrong']} | {r['accepted']}/12 "
                     f"| {r['wrong']}/12 | {share} | {fmt(r['error_macro'])} | "
                     f"{' / '.join(tfmt(t) for t in r['thresholds'])} |")
        L.append("")
    (OUT / "table.md").write_text("\n".join(L), encoding="utf-8", newline="\n")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharex=True)
    style = {"(a) primary risk models, seed 0": ("#0072B2", "-", "o"),
             "(a) primary risk models, seed 1": ("#0072B2", "--", "s"),
             "(a) primary risk models, seed 2": ("#0072B2", ":", "^"),
             "(b) refitted per seed (D2), seed 1": ("#D55E00", "--", "s"),
             "(b) refitted per seed (D2), seed 2": ("#D55E00", ":", "^"),
             "(c) range of three trainings": ("#009E73", "-", "D")}
    for name, (c, ls, mk) in style.items():
        pts = [r for r in rows if r["score"] == name and r["point"].startswith("k=") and r["accepted"]]
        for ax, key in zip(axes, ("error_macro", "wrong")):
            ax.plot([r["accepted"] for r in pts], [r[key] for r in pts], color=c, ls=ls, marker=mk, ms=4, lw=1.4,
                    label=name)
            s = next(r for r in rows if r["score"] == name and r["point"] == "training-safe")
            if s["accepted"]:
                ax.plot(s["accepted"], s[key], marker="*", ms=14, color=c, mec="black", mew=0.7, ls="none")
    axes[0].axhline(TOL, color="0.5", lw=0.8, ls=":")
    axes[0].set_ylabel("mean error of accepted fields (pp)")
    axes[1].set_ylabel("wrong accepts (error > 5 pp)")
    for ax in axes:
        ax.set_xlabel("held-out fields accepted, of 12")
        ax.set_xlim(-0.3, 12.5)
        ax.set_ylim(bottom=-0.1)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_yticks(range(0, 5))
    h, lab = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="*", ms=12, color="white", mec="black", ls="none"))
    lab.append("training-safe threshold")
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Fast BSE image: accept thresholds chosen on the two training specimens only", fontsize=11)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(OUT / "figure_e14.png", dpi=200)
    print((OUT / "table.md").read_text(encoding="utf-8").encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
