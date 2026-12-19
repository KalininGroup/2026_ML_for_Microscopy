"""Exploration 2 of the 2.11 dataset: visual reconstruction of the 'movies' + temporal dynamics.

The challenge 'videos' are NOT video files: they are simulated movies recorded as
trajectories (parquet). Here we reconstruct them as images (snapshots) and
animations (GIF), and explore the temporal dynamics, track durations and
statistics per condition/test.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = (
    Path(__file__).parent.parent
    / "data"
    / "Phage_tracking_kinetics_hackaton"
    / "public"
)
FIGS = Path(__file__).parent.parent / "figures" / "2.11"
OUT = Path(__file__).parent.parent / "outputs"
FIGS.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
sep = lambda t: print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")

# Example movies with bond truth (the richest to "see")
BOND_MOVIES = ["8PXAOX", "BWPU3Z", "9HV39E"]
# Data movie (no bonds), high noise, to see a "raw" recording
DATA_MOVIE = "3TWR9A"


def load(mid: str, folder: str = "data") -> pd.DataFrame:
    return pd.read_parquet(ROOT / folder / "tracks" / f"{mid}.parquet")


def load_bond(mid: str) -> pd.DataFrame:
    return pd.read_parquet(ROOT / "examples_bonds" / "tracks" / f"{mid}.parquet")


# ------------------------------------------------- A. SNAPSHOTS (see the movie as images)
sep("A. MOVIE SNAPSHOTS (100x100 um field at several times)")


def snapshots(
    df: pd.DataFrame,
    mid: str,
    has_bonds: bool,
):
    df = df.sort_values(["track_id", "frame"])
    fmin, fmax = int(df.frame.min()), int(df.frame.max())
    vmax = int(df.bonds.max()) if has_bonds and "bonds" in df.columns else 18
    targets = [
        round(fmin + (fmax - fmin) * i / 6) for i in range(7)
    ]  # 7 real times of the movie
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    for ax, t in zip(axes, targets):
        snap = df[df.frame == t]
        if has_bonds and "bonds" in snap.columns and len(snap):
            sc = ax.scatter(
                snap.x_um,
                snap.y_um,
                c=snap.bonds,
                cmap="viridis",
                s=18,
                vmin=1,
                vmax=vmax,
            )
        elif len(snap):
            sc = ax.scatter(
                snap.x_um,
                snap.y_um,
                c=snap.track_id.astype(int) % 20,
                cmap="tab20",
                s=18,
            )
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_title(f"frame={t}  ({len(snap)} particles)")
        ax.set_aspect("equal")
    axes[-1].axis("off")
    fig.colorbar(
        sc, ax=axes, label="bonds (k)" if has_bonds else "track_id", shrink=0.8
    )
    fig.suptitle(f"Movie {mid} — reconstruction (100x100 um field)")
    fig.subplots_adjust(right=0.9)
    fig.savefig(FIGS / f"movie_snapshots_{mid}.png", dpi=110)
    plt.close(fig)
    print(
        f"{mid}: snapshots saved ({len(df):,} points, {df.track_id.nunique()} tracks, frames {fmin}-{fmax})"
    )


for mid in BOND_MOVIES:
    snapshots(load_bond(mid), mid, has_bonds=True)
snapshots(load(DATA_MOVIE), DATA_MOVIE, has_bonds=False)


# ------------------------------------------------- B. animated GIF (the reconstructed "video")
sep("B. ANIMATED GIF (particles appearing, moving and disappearing)")


def make_gif(
    df: pd.DataFrame, mid: str, has_bonds: bool, step=10, max_tracks=250, fps=12
):
    df = df.sort_values(["track_id", "frame"])
    tids = df.track_id.unique()
    if len(tids) > max_tracks:
        tids = np.random.default_rng(0).choice(tids, max_tracks, replace=False)
    df = df[df.track_id.isin(tids)]
    frames = np.arange(df.frame.min(), df.frame.max() + 1, step)
    kmax = int(df.bonds.max()) if has_bonds and "bonds" in df.columns else 18
    # index by frame for fast drawing
    by_frame = {f: g for f, g in df.groupby("frame")}

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    scat = ax.scatter([], [], s=16, cmap="viridis" if has_bonds else "tab20")
    title = ax.set_title("")

    def update(i):
        f = frames[i]
        g = by_frame.get(f, by_frame.get(min(by_frame, key=lambda x: abs(x - f))))
        if g is None or len(g) == 0:
            scat.set_offsets(np.empty((0, 2)))
            return (scat,)
        if has_bonds:
            scat.set_array(g.bonds.to_numpy())
            scat.set_clim(1, kmax)
        else:
            scat.set_array((g.track_id.astype(int) % 20).to_numpy())
            scat.set_clim(0, 20)
        scat.set_offsets(g[["x_um", "y_um"]].to_numpy())
        title.set_text(f"t={f}  ({len(g)} particles)")
        return (scat, title)

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    out = FIGS / f"movie_{mid}.gif"
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"{mid}: GIF saved -> {out} ({len(frames)} frames, fps={fps})")


for mid in BOND_MOVIES:
    make_gif(load_bond(mid), mid, has_bonds=True)
make_gif(load(DATA_MOVIE), DATA_MOVIE, has_bonds=False)


# ------------------------------------------------- C. track SPAGHETTI (all trajectories)
sep("C. TRAJECTORY SPAGHETTI (all paths overlaid)")


def spaghetti(mid: str, has_bonds: bool):
    df = load_bond(mid) if has_bonds else load(mid)
    df = df.sort_values(["track_id", "frame"])
    fig, ax = plt.subplots(figsize=(7, 7))
    for tid, g in df.groupby("track_id"):
        c = g.bonds.mean() if has_bonds else g.frame.mean()
        ax.plot(
            g.x_um,
            g.y_um,
            lw=0.4,
            color=plt.cm.viridis((c - 1) / 17)
            if has_bonds
            else plt.cm.plasma(g.frame.mean() / 3600),
        )
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    ax.set_title(f"Movie {mid}: all trajectories (color = mean bonds / mean time)")
    fig.savefig(FIGS / f"movie_spaghetti_{mid}.png", dpi=110)
    plt.close(fig)
    print(f"{mid}: spaghetti saved")


for mid in BOND_MOVIES:
    spaghetti(mid, has_bonds=True)


# ------------------------------------------------- D. TEMPORAL DYNAMICS (how many particles at each time)
sep("D. TEMPORAL DYNAMICS: landings, departures and alive particles over time")


def temporal(df: pd.DataFrame, mid: str, has_bonds: bool, bins=24):
    df = df.sort_values(["track_id", "frame"])
    t0 = df.frame.min()
    t1 = df.frame.max()
    edges = np.linspace(t0, t1 + 1, bins + 1)
    # each track: start and end frame
    tl = df.groupby("track_id").frame.agg(["min", "max"])
    landings = np.histogram(tl["min"], bins=edges)[0]
    departures = np.histogram(tl["max"], bins=edges)[0]
    centers = (edges[:-1] + edges[1:]) / 2
    alive = np.array([((tl["min"] <= c) & (tl["max"] >= c)).sum() for c in centers])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(
        centers,
        landings,
        width=(edges[1] - edges[0]) * 0.9,
        alpha=0.6,
        label="landings (new tracks)",
    )
    ax.bar(
        centers,
        departures,
        width=(edges[1] - edges[0]) * 0.9,
        alpha=0.6,
        label="departures (tracks end)",
    )
    ax.plot(centers, alive, "k-", lw=2, label="alive particles")
    ax.set_xlabel("frame (time)")
    ax.set_ylabel("number of tracks")
    ax.set_title(f"Movie {mid}: population dynamics")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / f"movie_temporal_{mid}.png", dpi=110)
    plt.close(fig)
    print(
        f"{mid}: temporal saved. total landings={landings.sum()}, departures={departures.sum()}, "
        f"max alive={alive.max()}, final alive={alive[-1]}"
    )
    return centers, landings, departures, alive


for mid in BOND_MOVIES:
    temporal(load_bond(mid), mid, has_bonds=True)
temporal(load(DATA_MOVIE), DATA_MOVIE, has_bonds=False)


# ------------------------------------------------- E. Track duration (how long a particle lives)
sep("E. TRACK DURATION (frames lived) per movie")


def track_life(df: pd.DataFrame, mid: str):
    tl = df.groupby("track_id").frame.agg(["min", "max", "count"])
    life = tl["max"] - tl["min"] + 1
    print(
        f"{mid}: n_tracks={len(tl)}, median life={life.median():.0f} frames, "
        f"q25={life.quantile(0.25):.0f}, q75={life.quantile(0.75):.0f}, max={life.max()}"
    )
    return life


for mid in BOND_MOVIES:
    track_life(load_bond(mid), mid)
track_life(load(DATA_MOVIE), DATA_MOVIE)


# ------------------------------------------------- F. Bonds occupancy over time (examples_bonds)
sep("F. BONDS OCCUPANCY EVOLUTION (fraction of particles at each k, over time)")


def bonds_over_time(mid: str, bins=12):
    df = load_bond(mid).sort_values(["track_id", "frame"])
    t0, t1 = df.frame.min(), df.frame.max()
    edges = np.linspace(t0, t1 + 1, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    kmax = int(df.bonds.max())
    occ = []
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        w = df[(df.frame >= lo) & (df.frame < hi)]
        if len(w) == 0:
            occ.append(np.zeros(kmax + 1))
            continue
        vc = w.bonds.value_counts(normalize=True)
        row = np.zeros(kmax + 1)
        for k, v in vc.items():
            row[int(k)] = v
        occ.append(row)
    occ = np.array(occ)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ks = np.arange(kmax + 1)
    bottom = np.zeros(bins)
    for k in ks[1:]:
        ax.bar(
            centers,
            occ[:, k],
            bottom=bottom,
            width=(edges[1] - edges[0]) * 0.9,
            label=f"k={k}",
        )
        bottom += occ[:, k]
    ax.set_xlabel("frame (time)")
    ax.set_ylabel("fraction of positions")
    ax.set_title(f"Movie {mid}: bonds occupancy over time")
    ax.legend(ncol=6, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / f"movie_bonds_over_time_{mid}.png", dpi=110)
    plt.close(fig)
    print(f"{mid}: occupancy-vs-time saved")


for mid in BOND_MOVIES:
    bonds_over_time(mid)


# ------------------------------------------------- G. Per-condition statistics (1 movie per condition)
sep("G. PER CONDITION: tracks, mean life and displacement MSD")

cond = pd.read_csv(ROOT / "conditions.csv").drop(
    columns=["dt_s"]
)  # dt_s already comes from movies.csv
dm = pd.read_csv(ROOT / "data" / "movies.csv")
dm = dm.merge(cond, on="condition_id")


def msd(df: pd.DataFrame, lags=(1, 2, 4, 8)):
    """Mean global MSD over lags (um2/s)."""
    dt = df.t_s.iloc[1] - df.t_s.iloc[0] if len(df) > 1 else 1.0
    vals = []
    for tid, g in df.groupby("track_id"):
        g = g.sort_values("frame")
        xy = g[["x_um", "y_um"]].to_numpy()
        n = len(xy)
        for lag in lags:
            if n > lag:
                d2 = ((xy[lag:] - xy[:-lag]) ** 2).sum(axis=1)
                vals.append((lag, d2))
    if not vals:
        return np.nan
    num = sum(lag * d2.sum() for lag, d2 in vals)
    den = sum(lag * lag * len(d2) for lag, d2 in vals)
    return num / (4 * dt * den) if den else np.nan


rows = []
for cid, grp in dm.groupby("condition_id"):
    mid = grp.movie_id.iloc[0]  # 1 representative movie per condition
    df = load(mid)
    tl = df.groupby("track_id").frame.agg(["min", "max", "count"])
    life = tl["max"] - tl["min"] + 1
    rows.append(
        {
            "condition_id": cid,
            "particle": grp.particle.iloc[0],
            "N": grp.max_multivalency.iloc[0],
            "noise": grp.noise.iloc[0],
            "dt_s": grp.dt_s.iloc[0],
            "movie": mid,
            "n_tracks": len(tl),
            "life_med": life.median(),
            "MSD_um2s": msd(df),
        }
    )
percond = pd.DataFrame(rows)
print(percond.to_string(index=False))
percond.to_csv(OUT / "explore2_per_condition.csv", index=False)


# ------------------------------------------------- H. Test characterization
sep("H. TEST: what is known and what can be inferred")

tm = pd.read_csv(ROOT / "test" / "movies.csv")
print(f"test movies: {len(tm)}")
print("dt_s in test:", tm.dt_s.value_counts().to_dict())
print(
    f"label_fraction: min {tm.label_fraction.min():.3f} "
    f"median {tm.label_fraction.median():.3f} max {tm.label_fraction.max():.3f}"
)
print(
    f"n_tracks: min {tm.n_tracks.min():d} median {tm.n_tracks.median():.0f} "
    f"max {tm.n_tracks.max():d}"
)
print("n_frames:", tm.n_frames.value_counts().to_dict())
# the test does not include condition_id, particle or N: they must be inferred
print("test columns:", list(tm.columns))

print("\nDone. Figures in:", FIGS)
