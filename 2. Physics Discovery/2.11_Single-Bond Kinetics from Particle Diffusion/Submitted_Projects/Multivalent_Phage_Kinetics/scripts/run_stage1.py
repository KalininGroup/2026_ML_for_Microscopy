"""Stage 1 - data validation, preprocessing and QC.

    python scripts/run_stage1.py

Outputs
  results/stage1/movie_qc.csv        one row per movie (all four splits)
  results/stage1/track_qc.parquet    one row per track
  results/stage1/condition_qc.csv    per-condition aggregates
  results/stage1/checks.txt          pass/fail list of validation assertions
  figures/stage1/*.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from phagekin import plotting
from phagekin.config import CAT, FIGURES, RESULTS, TEXT2
from phagekin.io import load_all_movies, load_tracks
from phagekin.qc import movie_summary

plotting.setup()
import matplotlib.pyplot as plt  # noqa: E402

OUT = RESULTS / "stage1"
FIG = FIGURES / "stage1"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

movies = load_all_movies()
rows, ttabs, labelled_steps, dr2_samples = [], [], [], {}
for i, meta in movies.iterrows():
    df = load_tracks(meta["split"], meta["movie_id"])
    r, tt, s = movie_summary(df, meta)
    rows.append(r)
    tt.insert(0, "movie_id", meta["movie_id"])
    tt.insert(1, "split", meta["split"])
    ttabs.append(tt)
    nom = s["dr2"].dropna().to_numpy()
    dr2_samples[meta["movie_id"]] = rng.choice(nom, size=min(20000, nom.size), replace=False)
    if "bonds" in df:
        labelled_steps.append(s)
    if i % 20 == 0:
        print(f"  {i+1}/{len(movies)} {meta['split']}/{meta['movie_id']}", flush=True)

qc = pd.DataFrame(rows).merge(
    movies[["movie_id", "particle", "max_multivalency", "rel_particle_conc", "rel_lps_conc",
            "cond_dt_s", "movie_s", "field_um", "noise"]], on="movie_id", how="left")
qc.to_csv(OUT / "movie_qc.csv", index=False)
tracks = pd.concat(ttabs, ignore_index=True)
tracks.to_parquet(OUT / "track_qc.parquet", index=False)
lab = pd.concat(labelled_steps, ignore_index=True)

# ---------------------------------------------------------------- validation assertions
checks = []
def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))

known = qc[qc["condition_id"].notna()]
check("movies.csv dt equals condition dt", np.allclose(known["dt_meta"], known["cond_dt_s"]))
check("n_frames * dt equals movie_s", np.allclose(known["n_frames"] * known["dt_meta"], known["movie_s"]))
check("n_tracks in movies.csv equals observed", (qc["n_tracks_meta"] == qc["n_tracks_obs"]).all(),
      str(qc.loc[qc["n_tracks_meta"] != qc["n_tracks_obs"], "movie_id"].tolist()[:5]))
check("no duplicate (track_id, frame)", qc["dup_track_frame"].sum() == 0)
check("no non-positive dt within tracks", qc["nonpositive_dt"].sum() == 0)
check("no NaN coordinates", qc["nan_coords"].sum() == 0)
check("t_s == frame*dt (zero offset)", (qc["t_offset_max"].abs().max() < 1e-6) and (qc["t_offset_min"].abs().max() < 1e-6),
      f"offset range {qc['t_offset_min'].min():.3g}..{qc['t_offset_max'].max():.3g}")
check("dt == dframe*dt for every step", qc["dt_equals_dframe_x_dt"].all())
check("frames within [0, n_frames-1]", ((qc["frame_min"] >= 0) & (qc["frame_max"] <= qc["n_frames"] - 1)).all())
check("labelled bonds within 1..N", (qc.dropna(subset=["bonds_min"]).eval("bonds_min >= 1 and bonds_max <= max_multivalency")).all())
# |dk|>1 within one frame is allowed by a CTMC sampled at dt; compare with a 2nd-order Poisson estimate
lb = qc[qc["split"] == "examples_bonds"]
obs = lb["n_jump_gt1_nogap"].sum(); nst = lb["n_steps_nogap"].sum()
lam = (lb["n_up"].sum() + lb["n_down"].sum()) / nst            # transitions per frame
exp_ = nst * lam ** 2 / 2 * 0.5                                 # ~half of double events are same-direction
check("labelled |dk|>1 within one frame consistent with CTMC sampling (obs/exp in [0.3, 3])",
      0.3 < obs / exp_ < 3, f"observed {obs}, rough expectation {exp_:.0f}")
check("early (non-censored) track ends occur only at k<=2 (detachment, not tracking loss)",
      lb["max_k_last_uncensored"].max() <= 2, f"max k_last {lb['max_k_last_uncensored'].max()}")
(OUT / "checks.txt").write_text("\n".join(f"[{'PASS' if ok else 'FAIL'}] {n}  {d}" for n, ok, d in checks))

cond = (qc[qc["condition_id"].notna()]
        .groupby("condition_id")
        .agg(particle=("particle", "first"), N=("max_multivalency", "first"), noise=("noise", "first"),
             dt=("dt_meta", "first"), rel_part=("rel_particle_conc", "first"), rel_lps=("rel_lps_conc", "first"),
             movies=("movie_id", "size"), tracks_per_label=("n_tracks_obs", lambda v: np.nan),
             len_median=("len_median", "median"), frac_gap=("frac_steps_gap", "median"),
             frac_censored=("frac_tracks_censored_end", "median"),
             sigma2_eff=("sigma2_eff_cve", "median"), D_cve=("D_cve", "median"),
             kurtosis=("step_kurtosis", "median")))
tpl = (qc.assign(tpl=qc["n_tracks_obs"] / qc["label_fraction"]).groupby("condition_id")["tpl"].median())
cond["tracks_per_label"] = tpl
cond.to_csv(OUT / "condition_qc.csv")

# ---------------------------------------------------------------- figures
# F1. Track counts vs label fraction (arrival ~ label_fraction * particle conc * LPS)
fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.2))
k = qc[qc["condition_id"].notna()].copy()
k["expected"] = k["label_fraction"] * k["rel_particle_conc"]
for j, (rp, g) in enumerate(k.groupby("rel_particle_conc")):
    ax[0].scatter(g["label_fraction"], g["n_tracks_obs"], s=14, color=CAT[j], label=f"rel. particle conc {rp:g}",
                  edgecolor="white", linewidth=0.5)
ax[0].set_xlabel("label fraction"); ax[0].set_ylabel("observed tracks per movie")
ax[0].set_title("Track count vs label fraction"); ax[0].legend(fontsize=7)
t = qc[qc["split"] == "test"]
ax[1].hist(t["label_fraction"], bins=20, color=CAT[0], alpha=0.85, label="test")
ax[1].hist(k["label_fraction"], bins=20, histtype="step", color=TEXT2, linewidth=1.2, label="labelled-condition movies")
ax[1].set_xlabel("label fraction"); ax[1].set_ylabel("movies"); ax[1].set_title("Label-fraction distribution")
ax[1].legend(fontsize=7)
fig.savefig(FIG / "s1_track_counts.png"); plt.close(fig)

# F2. Track length ECDF by split + sampling-gap histogram
fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.2))
for j, sp in enumerate(["examples_bonds", "examples_kinetics", "data", "test"]):
    L = np.sort(tracks.loc[tracks["split"] == sp, "n_obs"].to_numpy())
    ax[0].step(L, np.arange(1, L.size + 1) / L.size, where="post", color=CAT[j], label=f"{sp} (n={L.size})")
ax[0].set_xscale("log"); ax[0].set_xlabel("observations per track"); ax[0].set_ylabel("ECDF")
ax[0].set_title("Track-length distribution"); ax[0].legend(fontsize=7)
ax[1].bar(qc["dt_meta"].astype(str).value_counts().index, qc["dt_meta"].astype(str).value_counts().values, color=CAT[0])
ax[1].set_xlabel("frame interval dt (s)"); ax[1].set_ylabel("movies (all splits)"); ax[1].set_title("Frame intervals")
fig.savefig(FIG / "s1_track_lengths_dt.png"); plt.close(fig)

# F3. Arrival-time histograms by condition (first-observed time / movie length), normalised per movie
fig, axs = plt.subplots(3, 5, figsize=(11, 6), sharex=True)
bins = np.linspace(0, 1, 13)
tq = tracks.merge(qc[["movie_id", "condition_id", "n_frames", "dt_meta"]], on="movie_id")
tq["u"] = tq["t_first"] / (tq["n_frames"] * tq["dt_meta"])
for ax, (cid, g) in zip(axs.flat, tq[tq["condition_id"].notna()].groupby("condition_id")):
    for mid, gm in g.groupby("movie_id"):
        h, _ = np.histogram(gm["u"].clip(upper=0.9999), bins)
        # exclude tracks present at frame 0 from the first bin (left-censored, not arrivals)
        h0, _ = np.histogram(gm.loc[gm["first_frame"] == 0, "u"], bins)
        h = h - h0
        ax.plot(0.5 * (bins[1:] + bins[:-1]), h / max(h[:2].mean(), 1), color=CAT[0], alpha=0.35, linewidth=1)
    c = qc[qc["condition_id"] == cid].iloc[0]
    ax.set_title(f"{cid} {c['particle']} N={int(c['max_multivalency'])} dt={c['dt_meta']:g}s" + (" high noise" if c["noise"] == "high" else ""), fontsize=8)
    ax.axhline(1, color=TEXT2, linewidth=0.6)
for ax in axs[-1]:
    ax.set_xlabel("movie time / duration")
fig.supylabel("new tracks per bin / mean of first 2 bins", fontsize=9)
fig.suptitle("New-track rate over the movie, one line per movie (frame-0 tracks excluded)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "s1_arrivals_by_condition.png"); plt.close(fig)

# F4. Model-free motion fingerprint: sigma2_eff vs D_cve, conditions vs test movies
fig, ax = plt.subplots(figsize=(5.6, 4.0))
kk = qc[qc["condition_id"].notna()]
groups = {"dt=1 s, standard": (kk["dt_meta"] == 1) & (kk["noise"] == "standard"),
          "dt=1 s, high noise": (kk["noise"] == "high"),
          "dt=0.2 s": kk["dt_meta"] == 0.2, "dt=5 s": kk["dt_meta"] == 5}
for j, (lab_, msk) in enumerate(groups.items()):
    g = kk[msk]
    ax.scatter(g["D_cve"], g["sigma2_eff_cve"], s=18, color=CAT[j], label=lab_, edgecolor="white", linewidth=0.5)
tt_ = qc[qc["split"] == "test"]
ax.scatter(tt_["D_cve"], tt_["sigma2_eff_cve"], s=18, facecolor="none", edgecolor=TEXT2, linewidth=0.8, label="test (unknown condition)")
ax.set_xlabel(r"$D_{\rm CVE}$ population-average ($\mu$m$^2$/s)")
ax.set_ylabel(r"$\sigma^2_{\rm eff} = -\langle\Delta x_n\Delta x_{n+1}\rangle$ ($\mu$m$^2$)")
ax.set_title("Motion fingerprint per movie"); ax.legend(fontsize=7)
fig.savefig(FIG / "s1_motion_fingerprint.png"); plt.close(fig)

# F5. Labelled movies: occupancy and one-step displacement by bond state
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
N = 6
cols = plotting.k_cmap(N)
lm = qc[qc["split"] == "examples_bonds"]
w = 0.26
for j, (_, r) in enumerate(lm.iterrows()):
    ax[0].bar(np.arange(1, N + 1) + (j - 1) * w, [r[f"occ_k{q}"] for q in range(1, N + 1)], width=w * 0.92,
              color=CAT[j], label=f"{r['movie_id']} ({r['condition_id']})")
ax[0].set_xlabel("bond number k"); ax[0].set_ylabel("fraction of positions"); ax[0].set_title("Labelled state occupancy")
ax[0].legend(fontsize=7)
lab["k_prev"] = lab.groupby(["movie_id", "track_id"])["bonds"].shift(1)
steady = lab[(lab["k_prev"] == lab["bonds"]) & lab["dr2"].notna()]
edges = np.linspace(-4, 1.3, 60)
for q in range(1, N + 1):
    v = steady.loc[steady["bonds"] == q, "dr2"] / (4 * steady.loc[steady["bonds"] == q, "dt"])
    ax[1].hist(np.log10(v[v > 0]), bins=edges, histtype="step", density=True, color=cols[q - 1], linewidth=1.4, label=f"k={q}")
ax[1].set_xlabel(r"$\log_{10}[\Delta r^2/(4\Delta t)]$ ($\mu$m$^2$/s), state unchanged")
ax[1].set_ylabel("density"); ax[1].set_title("One-step displacement by bond state"); ax[1].legend(fontsize=7, ncol=2)
mm = steady.groupby(["movie_id", "bonds"]).apply(lambda g: g["dr2"].mean() / (4 * g["dt"].mean()), include_groups=False).unstack(0)
for j, mid in enumerate(mm.columns):
    ax[2].plot(mm.index, mm[mid] * mm.index, "o-", color=CAT[j], label=mid)
ax[2].set_xlabel("bond number k"); ax[2].set_ylabel(r"$k\cdot\langle\Delta r^2\rangle/(4\Delta t)$ ($\mu$m$^2$/s)")
ax[2].set_title("Naive 1-lag check of $D_k\\propto1/k$ (noise not removed)"); ax[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "s1_labelled_states.png"); plt.close(fig)

# F6. Example labelled trajectories coloured by bond number
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, mid in zip(axs, lab["movie_id"].unique()):
    g = lab[lab["movie_id"] == mid]
    tid = g.groupby("track_id")["bonds"].agg(lambda b: b.nunique()).sort_values().index[-1]  # most state changes
    tr = g[g["track_id"] == tid]
    ax.plot(tr["t_s"], tr["bonds"], color=TEXT2, linewidth=0.8, drawstyle="steps-post")
    ax2 = ax.twinx(); ax2.grid(False)
    ax2.plot(tr["t_s"], np.sqrt(tr["dr2"]), color=CAT[1], linewidth=0.4, alpha=0.7)
    ax.set_xlabel("time (s)"); ax.set_ylabel("true bonds k", color=TEXT2); ax2.set_ylabel(r"step length ($\mu$m)", color=CAT[1])
    ax.set_title(f"{mid} track {tid}")
fig.tight_layout(); fig.savefig(FIG / "s1_example_tracks.png"); plt.close(fig)

# ---------------------------------------------------------------- console report
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
print("\n".join(f"[{'PASS' if ok else 'FAIL'}] {n}  {d}" for n, ok, d in checks))
print("\nPer-condition QC:\n", cond.round(4).to_string())
print("\nLabelled movies:\n", lm[["movie_id", "condition_id", "label_fraction", "n_tracks_obs", "len_median",
      "frac_tracks_censored_end", "frac_tracks_start0", "frac_steps_gap", "n_up", "n_down", "frac_first_k1",
      "frac_last_k1_uncensored", "sigma2_eff_cve", "D_cve"] + [f"occ_k{q}" for q in range(1, 7)]].round(4).to_string())
print("\nTest movies: dt counts", qc[qc["split"] == "test"]["dt_meta"].value_counts().to_dict())
print("Gap stats (all): frac steps with gap median/max", qc["frac_steps_gap"].median(), qc["frac_steps_gap"].max(),
      "max gap frames", qc["max_gap_frames"].max())
print("Coordinates outside field (known conditions): max frac", qc["frac_outside_field"].max())
