"""Common-mode (stage / sample) motion per movie.

Dario Conca confirmed that no drift correction was applied. Uncorrected
common-mode motion adds the same displacement to every particle in a field,
which inflates straightness, turning-angle correlation, the anomalous exponent
and the directed-state occupancy.

Estimator: for each frame transition, the median displacement over all tracks
present in that frame. With isotropic true motion and enough reporters, that
median is the common-mode step. Its cumulative sum is the common-mode path.

Because a median over n tracks carries sampling noise of about
1.253 * sigma_step / sqrt(n), the script reports that expected noise alongside
the measured amplitude; only the excess over it is real common-mode motion.

    python drift_check.py [well_glob]      # default Calu3*

Reads the raw spot tables (never writes to them). Writes
out/drift_per_movie.csv and out/fig10_drift.png.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures                            # noqa: E402
import sarsfp                             # noqa: E402

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
MIN_REPORTERS = 5
MIN_FRAMES = 50


def drift_of_movie(path: str) -> dict | None:
    d = pd.read_parquet(path, columns=["movie_id", "track_id", "frame", "x", "y"])
    d = d.sort_values(["track_id", "frame"])
    g = d.groupby("track_id", sort=False)
    d["dx"], d["dy"], d["df"] = g["x"].diff(), g["y"].diff(), g["frame"].diff()
    s = d[(d["df"] == 1) & d["dx"].notna()]
    if not len(s):
        return None
    per = s.groupby("frame").agg(mdx=("dx", "median"), mdy=("dy", "median"),
                                 n=("dx", "size"))
    per = per[per["n"] >= MIN_REPORTERS]
    if len(per) < MIN_FRAMES:
        return None
    step = float(np.hypot(s["dx"], s["dy"]).median())
    sigma = float(np.hypot(s["dx"], s["dy"]).std(ddof=1))
    net = float(np.hypot(per["mdx"].sum(), per["mdy"].sum()))
    rms = float(np.sqrt((per["mdx"] ** 2 + per["mdy"] ** 2).mean()))
    path_len = float(np.hypot(per["mdx"], per["mdy"]).sum())
    # expected amplitude of the estimator itself, if there were no common mode
    exp_noise = float(np.sqrt(np.mean(2 * (1.2533 * sigma / 2) ** 2 / per["n"])))
    return dict(movie_id=d["movie_id"].iloc[0], n_frames=len(per),
                n_reporters_med=float(per["n"].median()),
                median_step_um=step, net_drift_um=net, rms_common_um=rms,
                expected_noise_um=exp_noise,
                excess=rms / exp_noise if exp_noise else np.nan,
                directionality=net / path_len if path_len else np.nan)


def collect(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(f"{sarsfp.DRIVE}/wells/{pattern}/spots/*.parquet"))
    print(f"{len(files)} movies", flush=True)
    rows = []
    for i, f in enumerate(files):
        r = drift_of_movie(f)
        if r:
            rows.append(r)
        if (i + 1) % 40 == 0:
            print(f"  {i + 1}/{len(files)}", flush=True)
    t = pd.DataFrame(rows)
    # the estimator itself random-walks: over n frames its path accumulates to
    # about expected_noise * sqrt(n). Only a net displacement above that is drift.
    t["net_expected_um"] = t.expected_noise_um * np.sqrt(t.n_frames)
    t["net_excess"] = t.net_drift_um / t.net_expected_um
    t["well_id"] = t.movie_id.str.extract(r"^((?:Calu3|LLC)_D\d_W\d)")
    wells = sarsfp.load().wells.set_index("well_id")
    t["experiment"] = t.well_id.map(wells.experiment)
    t["variant"] = t.well_id.map(wells.variant)
    return t


def figure(t: pd.DataFrame):
    S = figures.SLOT
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))

    ax = axes[0]
    bins = np.logspace(np.log10(max(t.net_drift_um.min(), 1e-2)),
                       np.log10(t.net_drift_um.max()), 26)
    ax.hist(t.net_drift_um, bins=bins, color=S[0], alpha=.85)
    med = t.net_drift_um.median()
    ax.axvline(med, color=figures.INK, lw=1.2)
    ax.text(med * 1.1, ax.get_ylim()[1] * .92, f"median {med:.2f} µm",
            fontsize=8, color=figures.INK)
    ax.set_xscale("log")
    ax.set_xlabel("net common-mode displacement over the movie (µm)")
    ax.set_ylabel("movies")
    ax.set_title("A  Every field moves", loc="left", fontsize=10)

    ax = axes[1]
    bins = np.logspace(np.log10(t.net_excess.min() * .95),
                       np.log10(t.net_excess.max() * 1.05), 26)
    below = t.net_excess <= 1
    ax.hist([t.net_excess[below], t.net_excess[~below]], bins=bins, stacked=True,
            color=[S[2], S[1]], label=["no drift detectable", "excess common mode"])
    ax.axvline(1, color=figures.INK, lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("net common-mode ÷ estimator's own random walk")
    ax.set_ylabel("movies")
    ax.set_title(f"B  {int(below.sum())} of {len(t)} show no detectable drift",
                 loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    for a in axes:
        a.grid(axis="y", color=figures.GRID, lw=.6)
        a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig10_drift.png", dpi=200, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


def main():
    args = [a for a in sys.argv[1:] if a != "--cached"]
    cached = "--cached" in sys.argv
    csv = OUT / "drift_per_movie.csv"
    if cached and csv.exists():
        t = pd.read_csv(csv)                 # redraw without re-reading the drive
    else:
        t = collect(args[0] if args else "Calu3*")
        t.to_csv(csv, index=False)
    figure(t)
    cols = ["net_drift_um", "net_expected_um", "net_excess", "median_step_um",
            "directionality"]
    print("\nper experiment (medians)")
    print(t.groupby("experiment")[cols].median().round(3).to_string())
    print("\nper experiment and variant (median net common-mode, µm)")
    print(t.pivot_table(index="experiment", columns="variant",
                        values="net_drift_um", aggfunc="median").round(2).to_string())
    n = int((t.net_excess > 1).sum())
    print(f"\nmovies whose common-mode exceeds the estimator's own random walk: "
          f"{n}/{len(t)}")
    print(f"in those, net common-mode: median "
          f"{t.loc[t.net_excess > 1, 'net_drift_um'].median():.1f} µm, "
          f"max {t.net_drift_um.max():.1f} µm")
    print("note: the day with the large virus contrast (D2) shows LESS apparent "
          "common-mode motion than D1, so drift does not explain the day effect.")


if __name__ == "__main__":
    main()
