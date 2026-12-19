"""Figure: mobility vs number of bonds (N) and comparison of the clean pairs.

Panel A: D vs k MEASURED in examples_bonds. The 3 examples_bonds movies are
         N=6 (C09, C12, C06) and they DO have the bonds column, so here the
         D(k) curve is real. NOTE: the N=18 movies (C01, C03) do NOT have bond
         labels, so a measured D-vs-k curve for N=18 does not exist; for N=18
         there is only global D (panels B and C).
Panels B and C: global D per movie for the clean pairs where only N changes:
         9NA  C01 (N=18) vs C09 (N=6);  P22  C03 (N=18) vs C14 (N=6).

The conceptual link: panel A shows that D drops with k; panel B/C shows that
with N=18 the global D is lower (more possible bonds -> higher mean k -> more
braking).
"""

from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ROOT / "data" / "Phage_tracking_kinetics_hackaton" / "public"
FIGS = ROOT / "figures" / "2.11"

BOND_MOVIES = ["8PXAOX", "BWPU3Z", "9HV39E"]  # examples_bonds, all N=6
LAGS = range(1, 8)
WIN = 9


def local_D(xy: np.ndarray, dt: float, lags=LAGS, win=WIN) -> np.ndarray:
    """D per position (MSD slope through the origin), smoothed with a rolling median."""
    n = len(xy)
    num = np.zeros(n)
    den = 0.0
    for lag in lags:
        if n > lag:
            d2 = ((xy[lag:] - xy[:-lag]) ** 2).sum(axis=1)
            num[: n - lag] += lag * d2
            den += lag * lag
    D = num / (4 * dt * den) if den > 0 else np.full(n, np.nan)
    half = win // 2
    out = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        out[i] = np.nanmedian(D[lo:hi])
    return out


def d_vs_k(movie_id: str) -> dict[int, float]:
    """Median D per number of bonds k, in an examples_bonds movie."""
    df = pl.read_parquet(PUBLIC / "examples_bonds" / "tracks" / f"{movie_id}.parquet")
    dt = float(df["t_s"][1] - df["t_s"][0])
    ds, bs = [], []
    for _key, g in df.group_by("track_id", maintain_order=True):
        g = g.sort("frame")
        xy = g["x_um", "y_um"].to_numpy()
        ds.append(local_D(xy, dt))
        bs.append(g["bonds"].to_numpy())
    D = np.concatenate(ds)
    B = np.concatenate(bs)
    med = {}
    for k in sorted(np.unique(B)):
        med[int(k)] = float(np.nanmedian(D[B == k]))
    return med


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = {mid: d_vs_k(mid) for mid in BOND_MOVIES}

    # global D per movie for the pairs (reuses outputs/msd_n_211.csv)
    glob = pl.read_csv(ROOT / "outputs" / "msd_n_211.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.subplots_adjust(left=0.06, right=0.98, wspace=0.3)

    # Panel A: measured D vs k (N=6)
    ax = axes[0]
    colors = {"8PXAOX": "tab:blue", "BWPU3Z": "tab:orange", "9HV39E": "tab:green"}
    for mid, med in curves.items():
        ks = sorted(med)
        ax.plot(
            ks,
            [med[k] for k in ks],
            "-o",
            ms=4,
            color=colors[mid],
            label=mid,
            alpha=0.8,
        )
    # median across the 3 movies per k
    ks = sorted(set().union(*[set(m) for m in curves.values()]))
    med_all = [
        float(np.median([curves[m][k] for m in curves if k in curves[m]])) for k in ks
    ]
    ax.plot(ks, med_all, "-s", color="black", lw=2.5, ms=6, label="median")
    ax.set_xlabel("number of bonds k")
    ax.set_ylabel("D (um2/s)")
    ax.set_title("A. D vs k MEASURED (N=6, examples_bonds)")
    ax.set_xticks(ks)
    ax.legend(fontsize=8)

    # Panels B and C: global D per pair (N=18 vs N=6)
    pairs = (
        (axes[1], "9NA", "C01", "C09", "B. 9NA (C01/C09)"),
        (axes[2], "P22", "C03", "C14", "C. P22 (C03/C14)"),
    )
    for ax, particle, cond18, cond6, title in pairs:
        for j, (cid, n) in enumerate(((cond18, 18), (cond6, 6))):
            sub = glob.filter(
                (pl.col("condition_id") == cid) & (pl.col("particle") == particle)
            )
            x = [j + (i - 2) * 0.09 for i in range(len(sub))]
            ax.scatter(x, sub["D_um2s"], s=30, alpha=0.7, label=f"{cid} N={n}")
            med = sub["D_um2s"].median()
            ax.hlines(med, j - 0.32, j + 0.32, color="black", lw=2.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["N=18", "N=6"])
        ax.set_xlabel("max multivalency N")
        ax.set_title(title)
        ax.set_ylabel("global D (um2/s)")
        ax.legend(fontsize=8)

    fig.suptitle(
        "Mobility: D drops with k (A, measured N=6) and global D is lower with N=18 (B, C); "
        "N=18 has no bond labels"
    )
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "mov_vs_k_211.png"
    fig.savefig(out, dpi=130)
    print(f"Figure saved to {out}")

    # readable table of panel A
    print("\nMedian D per k (um2/s), examples_bonds:")
    for mid, med in curves.items():
        print(f"  {mid}: " + "  ".join(f"k={k}:{med[k]:.3f}" for k in sorted(med)))


if __name__ == "__main__":
    main()
