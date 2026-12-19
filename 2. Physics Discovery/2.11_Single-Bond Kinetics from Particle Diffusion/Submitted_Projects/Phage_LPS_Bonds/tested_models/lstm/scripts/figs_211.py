"""Matplotlib figures for the 2.11 report -> figures/2.11/.

Migrated from notes/reto-hackathon3/scripts/2.11/figs_211.py (root repo) to this repo.
Reads the dataset from data/Phage_tracking_kinetics_hackaton/public and writes to figures/2.11.

Five figures are computed from the data (Dk_curve, bonds_ocupacion, bonds_pred_vs_true,
ruido_msd, track_bonds_ejemplo). Two use baseline measurements recorded in the
2026-12-14 session (kinetics_pred_vs_true, evento_tasas); they are hardcoded with
their source to reproduce exactly the report figures.

Run: uv run python scripts/figs_211.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = (
    Path(__file__).parent.parent
    / "data"
    / "Phage_tracking_kinetics_hackaton"
    / "public"
)
OUT = Path(__file__).parent.parent / "figures" / "2.11"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 10,
        "axes.titlesize": 11,
    }
)
BCOLORS = {
    1: "#4c9be8",
    2: "#5fae5f",
    3: "#e1a95f",
    4: "#d98c5f",
    5: "#b05f8f",
    6: "#8046a5",
}


def local_D(df, lags=range(1, 8), win=9):
    """D per position (MSD slope through the origin) + rolling median per track."""
    out = []
    for tid, g in df.groupby("track_id", sort=False):
        g = g.sort_values("frame")
        xy = g[["x_um", "y_um"]].to_numpy()
        dt = (g.t_s.iloc[1] - g.t_s.iloc[0]) if len(g) > 1 else 1.0
        n = len(xy)
        num = np.zeros(n)
        den = 0.0
        for lag in lags:
            if n > lag:
                d2 = ((xy[lag:] - xy[:-lag]) ** 2).sum(axis=1)
                num[: n - lag] += lag * d2
                den += lag * lag
        D = num / (4 * dt * den) if den > 0 else np.full(n, np.nan)
        Dsm = pd.Series(D).rolling(win, center=True, min_periods=1).median().to_numpy()
        out.append(
            pd.DataFrame(
                {
                    "track_id": tid,
                    "frame": g.frame.to_numpy(),
                    "D_local": D,
                    "D_smooth": Dsm,
                    "bonds": g.bonds.to_numpy() if "bonds" in g else np.nan,
                    "x": g.x_um.to_numpy(),
                    "y": g.y_um.to_numpy(),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------- examples_bonds data
bdir = ROOT / "examples_bonds" / "tracks"
bmovies = pd.read_csv(ROOT / "examples_bonds" / "movies.csv")

Ds = []
med_by_k = []
for mid in bmovies.movie_id:
    df = pd.read_parquet(bdir / f"{mid}.parquet")
    d = local_D(df)
    Ds.append(d)
    med_by_k.append(d.groupby("bonds").D_local.median())

# ---- Figure 2: D(k) curve with global fit ----
glob = pd.concat(med_by_k, axis=1).mean(axis=1)
ks = glob.index.to_numpy(float)
b, a = np.polyfit(np.log(ks), np.log(glob.to_numpy(float)), 1)
alpha = -b
A = np.exp(a)

fig, ax = plt.subplots(figsize=(6, 4.2))
for mid, d in zip(bmovies.movie_id, Ds):
    med = d.groupby("bonds").D_local.median()
    ax.plot(med.index, med.to_numpy(), "o-", label=mid, alpha=0.7)
kk = np.linspace(1, 6, 100)
ax.plot(
    kk,
    A * kk ** (-alpha),
    "--",
    color="#d62728",
    label=f"fit D(k)={A:.2f}·k^-{alpha:.2f}",
)
ax.set_xlabel("number of bonds k")
ax.set_ylabel("local diffusion D (um2/s)")
ax.set_title("Mobility drops with the number of bonds (examples_bonds)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "Dk_curve.png")
plt.close(fig)

# ---- Figure 6: bonds occupancy in the 3 movies ----
fig, ax = plt.subplots(figsize=(7, 4.2))
occ = []
for mid, d in zip(bmovies.movie_id, Ds):
    s = d.bonds.value_counts(normalize=True).sort_index()
    s.name = mid
    occ.append(s)
occ = pd.concat(occ, axis=1).fillna(0)
x = np.arange(len(occ.index))
w = 0.25
for i, mid in enumerate(bmovies.movie_id):
    ax.bar(x + (i - 1) * w, occ[mid].to_numpy(), w, label=mid, color=plt.cm.tab10(i))
ax.set_xticks(x)
ax.set_xticklabels([f"k={int(k)}" for k in occ.index])
ax.set_ylabel("fraction of positions")
ax.set_title("Bonds occupancy in example movies")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "bonds_ocupacion.png")
plt.close(fig)

# ---- Figure 7: baseline classifier, predicted vs true bonds ----
fig, ax = plt.subplots(figsize=(5.5, 5))
all_true, all_pred = [], []
for mid, d in zip(bmovies.movie_id, Ds):
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.exp((a - np.log(np.clip(d.D_smooth, 1e-4, None))) / alpha)
    pred = np.clip(np.round(k), 1, 6).astype(int)
    all_true.append(d.bonds.to_numpy())
    all_pred.append(pred)
all_true = np.concatenate(all_true)
all_pred = np.concatenate(all_pred)
ax.scatter(
    all_true + np.random.default_rng(0).uniform(-0.2, 0.2, len(all_true)),
    all_pred + np.random.default_rng(1).uniform(-0.2, 0.2, len(all_pred)),
    s=3,
    alpha=0.15,
    color="#4c9be8",
)
ax.plot([0.5, 6.5], [0.5, 6.5], "--", color="#d62728", label="perfect prediction")
exact = (all_true == all_pred).mean()
ax.set_xlabel("true bonds")
ax.set_ylabel("predicted bonds (baseline)")
ax.set_title(f"Mobility-based classifier: accuracy={exact:.2f}")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "bonds_pred_vs_true.png")
plt.close(fig)


# ---- Figure 5: noise, MSD vs lag (high vs standard) ----
def msd_by_lag(df, maxlag=10):
    acc = np.zeros(maxlag + 1)
    cnt = np.zeros(maxlag + 1)
    for tid, g in df.groupby("track_id", sort=False):
        g = g.sort_values("frame")
        xy = g[["x_um", "y_um"]].to_numpy()
        for lag in range(1, maxlag + 1):
            if len(xy) > lag:
                d2 = ((xy[lag:] - xy[:-lag]) ** 2).sum(axis=1)
                acc[lag] += d2.sum()
                cnt[lag] += len(d2)
    return acc[1:] / cnt[1:]


mv = pd.read_csv(ROOT / "data" / "movies.csv")
high_mid = mv.query("condition_id=='C05'").movie_id.iloc[0]
std_mid = mv.query("condition_id=='C04'").movie_id.iloc[0]
df_high = pd.read_parquet(ROOT / "data" / "tracks" / f"{high_mid}.parquet")
df_std = pd.read_parquet(ROOT / "data" / "tracks" / f"{std_mid}.parquet")
lags = np.arange(1, 11)
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.plot(lags, msd_by_lag(df_std), "o-", label=f"{std_mid} (standard noise)")
ax.plot(lags, msd_by_lag(df_high), "s-", label=f"{high_mid} (high noise)")
ax.set_xlabel("lag (frames)")
ax.set_ylabel("MSD (um2)")
ax.set_title("Noise inflates the short-lag MSD")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "ruido_msd.png")
plt.close(fig)

# ---- Figure 3: example trajectory colored by bonds ----
mid = bmovies.movie_id.iloc[0]
d = Ds[0]
# track with most bond variety and sufficient length
nb = d.groupby("track_id").bonds.agg(["nunique", "count"])
cand = nb[(nb["count"] > 60)]
tid = cand["nunique"].idxmax() if len(cand) else d.track_id.iloc[0]
g = d[d.track_id == tid].sort_values("frame")
fig, ax = plt.subplots(figsize=(5.5, 5))
for bval in sorted(g.bonds.dropna().unique()):
    sub = g[g.bonds == bval]
    ax.plot(sub.x, sub.y, ".", ms=3, color=BCOLORS[int(bval)], label=f"k={int(bval)}")
ax.set_xlabel("x (um)")
ax.set_ylabel("y (um)")
ax.set_title(f"Trajectory {tid} colored by number of bonds")
ax.legend(fontsize=8, markerscale=2)
fig.tight_layout()
fig.savefig(OUT / "track_bonds_ejemplo.png")
plt.close(fig)

# ---- Figure 8: baseline predicted vs true kinetics ----
# Measurements recorded from the pipeline_211.py run (2026-12-14 session)
# on examples_kinetics: (true, predicted). The true values match
# examples_kinetics/kinetics.csv; the predicted ones come from the mobility baseline.
kin = {
    "SAUJ7P": {
        "kon": (0.0168859, 0.0234),
        "koff_kdig": (0.0205, 0.0272),
        "D_anchor": (0.6675645, 0.350),
    },
    "FZKVZK": {
        "kon": (0.0064832, 0.0308),
        "koff_kdig": (0.0038, 0.0240),
        "D_anchor": (0.6075312, 0.320),
    },
    "X6BIQ3": {
        "kon": (0.0082218, 0.0351),
        "koff_kdig": (0.0106, 0.0198),
        "D_anchor": (0.4012614, 0.315),
    },
}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, param in zip(axes, ["kon", "koff_kdig", "D_anchor"]):
    xs, ys, lbls = [], [], []
    for mid, vals in kin.items():
        t, p = vals[param]
        xs.append(t)
        ys.append(p)
        lbls.append(mid)
    ax.scatter(xs, ys, s=60, color="#4c9be8")
    lim = [min(xs + ys) * 0.5, max(xs + ys) * 2]
    ax.plot(lim, lim, "--", color="#d62728", label="perfect prediction")
    for x, y, lbl in zip(xs, ys, lbls):
        ax.annotate(lbl, (x, y), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("true")
    ax.set_ylabel("predicted (baseline)")
    ax.set_title(param.replace("_", "+"))
    ax.legend(fontsize=7)
fig.suptitle("Baseline kinetics estimation vs truth (log10 errors from 0.1 to 0.8)")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(OUT / "kinetics_pred_vs_true.png")
plt.close(fig)

# ---- Figure 4: event rates, observed vs kon(N-k)c model ----
# Measurements recorded from explore_211.py (2026-12-14 session) on the
# examples_bonds movies; gain_model uses the true kon of the corresponding condition.
ev = {
    "8PXAOX": {"gain_obs": 0.044, "gain_model": 0.046, "loss_obs": 0.040},
    "BWPU3Z": {"gain_obs": 0.013, "gain_model": 0.012, "loss_obs": 0.020},
    "9HV39E": {"gain_obs": 0.033, "gain_model": 0.040, "loss_obs": 0.043},
}
fig, ax = plt.subplots(figsize=(6, 4.2))
x = np.arange(len(ev))
ax.bar(
    x - 0.18,
    [v["gain_obs"] for v in ev.values()],
    0.35,
    label="observed gain",
    color="#4c9be8",
)
ax.bar(
    x + 0.18,
    [v["gain_model"] for v in ev.values()],
    0.35,
    label="model gain kon(N-k)c",
    color="#d62728",
)
ax.set_xticks(x)
ax.set_xticklabels(list(ev.keys()))
ax.set_ylabel("rates per frame")
ax.set_title("Bond change rates match the model")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "evento_tasas.png")
plt.close(fig)

print("2.11 figures generated in", OUT)
for f in sorted(OUT.glob("*.png")):
    print(" -", f.name)
