"""README figures, built from the solution artifacts.

Reads ``truth()`` of the practice seeds to score the shrinkage curve, so it
lives in ``research/`` and is never part of the submission.

Inputs:
  outputs/run_L1_seed3/                          images of practice seed 3
  submissions/titan-l1/results.json              research/deliverable_results.py
  submissions/titan-l1/members/                  ensemble members per seed
  submissions/titan-l1/data/profile_barrier.json research/profile_barrier.py
  submissions/titan-l1/data/basin_accuracy_seed3.json  research/basin_accuracy.py
  artifacts/observable_fisher_L1.json            diagnose_observables.py

Usage:
    python research/make_readme_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))

import aggregate_candidates as ac  # noqa: E402
import deliverable_results as dr  # noqa: E402
import score_theta as st  # noqa: E402
from mlm3.column_oracle import ColumnOracle  # noqa: E402

SUB = ROOT / "submissions" / "titan-l1"
OUT = ROOT / "docs" / "figures"
RUN = ROOT / "outputs" / "run_L1_seed3"

BLUE, ORANGE, GREY, RED, GREEN = "#1f5fa8", "#e07b20", "#9a9a9a", "#c0392b", "#2e8b57"
SEED_COLORS = {3: BLUE, 777: ORANGE, 5: GREEN}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 160,
                     "savefig.bbox": "tight"})


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def short(name: str) -> str:
    return (name.replace("_mT_per_unit", "").replace("_lens", "")
            .replace("image_deflector", "deflector").replace("_deg", "")
            .replace("_mm", ""))


def crop(shot: str, half: int = 32) -> np.ndarray:
    a = np.load(RUN / "images" / f"{shot}.npy").astype(float)
    ys, xs = np.nonzero(a > 0.05 * a.max())
    cy, cx = int((ys.min() + ys.max()) / 2), int((xs.min() + xs.max()) / 2)
    return a[cy - half:cy + half, cx - half:cx + half]


def fig_images() -> None:
    shots = [("L1-ref-013-a0", "projector 2 = 0.90"),
             ("L1-ref-000-a0", "nominal"),
             ("L1-ref-015-a0", "projector 2 = 1.03"),
             ("L1-ref-016-a0", "projector 2 = 1.10\n(period 2.9 px, near Nyquist)"),
             ("L1-ref-004-a0", "diffraction = 1.10"),
             ("L1-ref-009-a0", "projector 1 = 0.90")]
    fig, axes = plt.subplots(1, len(shots), figsize=(13, 2.7))
    for ax, (shot, label) in zip(axes, shots):
        ax.imshow(np.sqrt(crop(shot)), cmap="magma", interpolation="nearest")
        ax.set_title(label, fontsize=8.5)
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("Real images of the 463 nm grating (64×64 px crops, "
                 "binning 4): one element moved at a time", fontsize=10)
    fig.savefig(OUT / "images.png")
    plt.close(fig)


def fig_progress() -> None:
    # Seed-3 figures documented in docs/INFORME_ANALISIS_Y_HALLAZGOS.md
    # (§5.5, §6.12, §6.14, §6.22); the submitted value comes from results.json.
    entrega = load(SUB / "results.json")["seeds"][0]["median_shrunk"]["accuracy"]
    pasos = [("flag filter\n(bug)", 0.1151, GREY),
             ("filter removed\n(§5.5)", 0.3288, GREY),
             ("ensemble_12\ndocument (§6.12)", 0.4098, GREY),
             ("archived\nartifact", 0.5203, "#cccccc"),
             ("median of\n4 members (§6.14)", 0.5302, ORANGE),
             ("submitted\npipeline", entrega, BLUE)]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    x = np.arange(len(pasos))
    ax.bar(x, [p[1] for p in pasos], color=[p[2] for p in pasos])
    for xi, (_, v, _) in zip(x, pasos):
        ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", fontsize=9)
    ax.axhline(0.3662, color=RED, ls="--", lw=1)
    ax.text(-0.45, 0.3662 + 0.012, "nominal 0.366", color=RED,
            ha="left", fontsize=8.5)
    ax.set_xticks(x, [p[0] for p in pasos], fontsize=8.5)
    ax.set_ylabel("accuracy (seed 3)")
    ax.set_ylim(0, 0.62)
    ax.set_title("How we reached 0.537 accuracy on seed 3")
    fig.savefig(OUT / "seed3_progress.png")
    plt.close(fig)


def fig_results(res: dict) -> None:
    seeds = [r["seed"] for r in res["seeds"]]
    rows = {"nominal": [], "median": [], "median_shrunk": []}
    for key in rows:
        rows[key] = [r[key]["total"] for r in res["seeds"]] + [res["mean_total"][key]]
    labels = [f"seed {s}" for s in seeds] + ["mean"]
    x = np.arange(len(labels))
    w = 0.27
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(x - w, rows["nominal"], w, color=GREY, label="nominal design")
    ax.bar(x, rows["median"], w, color=ORANGE, label="median of 4 fits")
    ax.bar(x + w, rows["median_shrunk"], w, color=BLUE, label="+ shrinkage (submitted)")
    for xi, v in zip(x + w, rows["median_shrunk"]):
        ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, labels)
    ax.set_ylabel("official total score")
    ax.set_ylim(0, 0.75)
    ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper center")
    ax.set_title("Same frozen protocol on the three practice seeds")
    fig.savefig(OUT / "results_by_seed.png")
    plt.close(fig)


def fig_members(res: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, r in enumerate(res["seeds"]):
        acc = r["member_accuracy"]
        ax.scatter([i - 0.15] * len(acc), acc, color=GREY, s=40, zorder=3,
                   label="each member" if i == 0 else None)
        ax.scatter(i + 0.05, r["median"]["accuracy"], marker="D", color=ORANGE,
                   s=70, zorder=3, label="median" if i == 0 else None)
        ax.scatter(i + 0.2, r["median_shrunk"]["accuracy"], marker="*",
                   color=BLUE, s=170, zorder=3,
                   label="median + shrinkage" if i == 0 else None)
        ax.scatter(i + 0.35, r["nominal"]["accuracy"], marker="_", color=RED,
                   s=300, lw=2.5, zorder=3, label="nominal" if i == 0 else None)
    ax.set_xticks(range(len(res["seeds"])),
                  [f"seed {r['seed']}" for r in res["seeds"]])
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 0.65)
    ax.set_xlim(-0.6, len(res["seeds"]) - 0.3)
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper center")
    ax.set_title("Combine, do not select: members, median and shrinkage")
    fig.savefig(OUT / "members_vs_median.png")
    plt.close(fig)


def fig_shrinkage() -> None:
    targets = np.round(np.arange(0.3, 1.81, 0.05), 3)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    curves = []
    for seed, paths in dr.MEMBERS.items():
        truth = ColumnOracle("L1", seed).truth()
        median = ac.aggregate([ac.load_candidate(ROOT / p) for p in paths])
        nominal = dict(median, theta=list(median["nominal"]))
        raw = st.score(median, truth, sigma=dr.FLOOR)["total"]
        curve = [st.score(median, truth, sigma=dr.FLOOR, shrink=t)["total"]
                 for t in targets]
        curves.append(curve)
        c = SEED_COLORS[seed]
        ax.plot(targets, curve, color=c, label=f"seed {seed}")
        ax.axhline(st.score(nominal, truth, sigma=dr.FLOOR)["total"], color=c,
                   ls=":", lw=1)
        ax.scatter([targets[-1] + 0.08], [raw], color=c, marker="x")
    ax.plot(targets, np.mean(curves, axis=0), color="k", lw=2.2, label="mean")
    ax.axvline(0.8, color=RED, ls="--", lw=1)
    ax.text(0.81, 0.62, "chosen: 0.8", color=RED, fontsize=8.5)
    ax.axvline(0.9546, color=GREY, ls="--", lw=1)
    ax.text(0.965, 0.25, "prior RMS\n0.9546", color="#555", fontsize=8)
    ax.set_xlabel("target RMS of the displacement from the nominal (σ_p)   "
                  "× = no shrinkage")
    ax.set_ylabel("official total score")
    ax.set_ylim(0.2, 0.66)
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="lower center")
    ax.set_title("Shrinkage towards the prior: a wide plateau (dotted = nominal)")
    fig.savefig(OUT / "shrinkage.png")
    plt.close(fig)


def fig_cost_accuracy() -> None:
    d = load(SUB / "data" / "basin_accuracy_seed3.json")
    prior = [p for p in d["points"] if p["sample_index"] >= 0]
    refs = {p["label"]: p for p in d["points"] if p["sample_index"] < 0}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.scatter([p["data_cost"] for p in prior], [p["accuracy"] for p in prior],
               s=14, color=GREY, label="128 prior samples")
    marks = [("archivado_accuracy_0_5203", "archived artifact", BLUE),
             ("nominal", "nominal", RED),
             ("clean_pre_v2_model", "pre-v2 fit", ORANGE),
             ("current_v4_model", "v4 fit (bug)", "k")]
    for key, label, c in marks:
        p = refs[key]
        ax.scatter(p["data_cost"], p["accuracy"], s=80, color=c, marker="D", label=label)
    ax.axvline(114.188, color=GREEN, ls="--", lw=1)
    ax.text(130, 0.30, "truth: 114\n(noise floor)", color=GREEN, fontsize=8)
    rho = d["correlations"]["spearman_log_cost_vs_accuracy"]
    ax.set_xscale("log")
    ax.set_xlabel("data cost of the direct objective (log)")
    ax.set_ylabel("accuracy (seed 3)")
    ax.set_title(f"Cost does not predict accuracy (Spearman = {rho:.3f})")
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.12, 0.0))
    fig.savefig(OUT / "cost_vs_accuracy.png")
    plt.close(fig)


def fig_barrier() -> None:
    d = load(SUB / "data" / "profile_barrier.json")
    alpha = [r["alpha"] for r in d["rows"]]
    cost = [r["cost"] for r in d["rows"]]
    single = [sum(e["cost"] for e in r["worst_entries"]
                  if e["shot_id"] == "L1-ref-016-a0"
                  and e["observable"] == "log_magnification") for r in d["rows"]]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.semilogy(alpha, cost, "o-", color=BLUE, label="total data cost")
    ax.semilogy(alpha, np.maximum(single, 1e-1), "s--", color=RED,
                label="one entry: log M at projector 2 = 1.10")
    ax.set_xlabel("straight path: best estimate (0) → hidden truth (1)")
    ax.set_ylabel("cost (χ²/2)")
    ax.set_title("A 54× barrier, 82 % of it from one image")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center")
    fig.savefig(OUT / "barrier.png")
    plt.close(fig)


def fig_identifiability() -> None:
    a = load(ROOT / "artifacts" / "observable_fisher_L1.json")["analyses"]
    official = {r["parameter"]: r["ratio"] for r in a["official_12"]["rows"]}
    ours = {r["parameter"]: r["ratio"] for r in a["fit_full_official_noise"]["rows"]}
    names = sorted(ours, key=lambda n: ours[n])
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.barh(y + 0.2, [official[n] for n in names], 0.4, color=GREY,
            label="12 ideal observables (organisers' reference)")
    ax.barh(y - 0.2, [ours[n] for n in names], 0.4,
            color=[RED if ours[n] >= 0.1 else BLUE for n in names],
            label="our 5 observables, official noise")
    ax.axvline(0.1, color="k", ls="--", lw=1)
    ax.text(0.105, len(names) - 0.6, "well | coarse", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_yticks(y, [short(n) for n in names], fontsize=8.5)
    ax.set_xlabel("CRB / prior σ (log)")
    ax.set_title("Identifiability: 14 well and 4 coarse with what we actually measure")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(OUT / "identifiability.png")
    plt.close(fig)


def fig_errors(res: dict) -> None:
    names = list(res["seeds"][0]["error_over_prior_sigma"])
    mat = np.array([[r["error_over_prior_sigma"][n] for r in res["seeds"]]
                     for n in names])
    order = np.argsort(mat.mean(axis=1))
    fig, ax = plt.subplots(figsize=(5.2, 5.6))
    im = ax.imshow(mat[order], cmap="RdYlGn_r", vmin=0, vmax=2, aspect="auto")
    ax.set_yticks(range(len(names)), [short(names[i]) for i in order], fontsize=8.5)
    ax.set_xticks(range(len(res["seeds"])), [str(r["seed"]) for r in res["seeds"]])
    ax.set_xlabel("practice seed")
    for i, row in enumerate(mat[order]):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="|error| / prior σ (accuracy is 0 above 1)",
                 shrink=0.8)
    ax.set_title("Where the submitted estimate fails")
    fig.savefig(OUT / "errors_by_parameter.png")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    res = load(SUB / "results.json")
    fig_images()
    fig_progress()
    fig_results(res)
    fig_members(res)
    fig_shrinkage()
    fig_cost_accuracy()
    fig_barrier()
    fig_identifiability()
    fig_errors(res)
    print("figures written to", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
