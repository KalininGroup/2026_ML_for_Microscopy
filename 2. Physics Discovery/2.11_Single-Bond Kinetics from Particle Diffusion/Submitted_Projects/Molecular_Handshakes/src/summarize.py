"""Collect the fits: per-movie parameters, per-condition summaries with bootstrap CIs over the
replicate movies, P22 vs 9NA comparison, bond-number profiles, and challenge submission files.

Writes
  results/movie_params.csv        every movie: fitted and derived parameters
  results/condition_summary.csv   per condition: mean and 95 % bootstrap CI over movies
  results/p22_vs_9na.csv          matched-condition ratios P22 / 9NA with CIs
  results/bond_profile.csv        mean inferred n vs fraction of attached lifetime (complete tracks)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(__import__("os").environ.get("BONDKIN_DATA", ROOT / "data/public"))  # organiser data (Zenodo 24957323)
RES = ROOT / "results"
DATA = DATA_ROOT
rng = np.random.default_rng(0)

cond = pd.read_csv(DATA / "conditions.csv")
movies = pd.concat([pd.read_csv(DATA / s / "movies.csv").assign(set=s)
                    for s in ("examples_bonds", "examples_kinetics", "data", "test")], ignore_index=True)

# ---------------------------------------------------------------- per movie
fits = [json.loads(f.read_text()) for f in sorted((RES / "fits").glob("*_alpha.json"))]
F = pd.DataFrame(fits)
F["c_end"] = F.c.str[-1]
F["c_min"] = F.c.apply(min)
# N: data/examples from conditions.csv; test movies from results/n_choice.csv (likelihood), else 6
F = F.drop(columns=["set", "dt", "n_frames", "n_tracks"]).merge(movies, on="movie_id")
F = F.merge(cond.drop(columns=["dt_s"]), on="condition_id", how="left")
nc = (pd.read_csv(RES / "n_choice.csv").set_index("movie_id").N_choice
      if (RES / "n_choice.csv").exists() else pd.Series(dtype=int))
want = np.where(F.set == "test", F.movie_id.map(nc).fillna(6), F.max_multivalency)
F = F[F.N == want].copy()
F["D_anchor"] = F.D1 / F.alpha
F["beta"] = 1 / F.alpha - 1  # particle drag / anchor drag
F["bond_life_s"] = 1 / F.gamma

extra = []
for r in F.itertuples():
    b = pd.read_parquet(RES / "bonds" / f"{r.movie_id}_N{r.N}.parquet")
    nm = b.bonds_mean.to_numpy()
    tid, v, fr = b.track_id.to_numpy(), b.bonds_vit.to_numpy(), b.frame.to_numpy()
    # Viterbi dwell segments, interior only (both ends observed as changes)
    chg = np.r_[True, (tid[1:] != tid[:-1]) | (v[1:] != v[:-1])]
    seg = np.cumsum(chg)
    first = pd.Series(fr).groupby(seg).agg(["first", "last"])
    stid = pd.Series(tid).groupby(seg).first()
    interior = (stid.shift(1) == stid) & (stid.shift(-1) == stid)
    dw = (first["last"] - first["first"] + 1)[interior].to_numpy() * r.dt_s
    g = b.groupby("track_id")
    life = (g.frame.last() - g.frame.first()) * r.dt_s
    complete = (g.frame.first() > 0) & (g.frame.last() < r.n_frames - 1)
    extra.append(dict(movie_id=r.movie_id, mean_bonds=float(nm.mean()),
                      max_bonds_p99=float(np.quantile(b.bonds, 0.99)),
                      dwell_mean_s=float(dw.mean()) if len(dw) else np.nan,
                      n_events_vit=int(len(dw)), attached_median_s=float(life[complete].median()),
                      attached_mean_s=float(life[complete].mean()), n_complete=int(complete.sum()),
                      track_D_scale_sd=float(np.std(np.log(g.track_D_scale.first())))))
F = F.merge(pd.DataFrame(extra), on="movie_id")
cols = ["set", "movie_id", "condition_id", "particle", "N", "max_multivalency", "rel_particle_conc", "rel_lps_conc",
        "dt_s", "n_frames", "noise", "label_fraction", "n_tracks", "n_steps", "D1", "alpha", "beta", "D_anchor", "sh", "sigma2",
        "kon", "gamma", "bond_life_s", "c_end", "c_min", "eps", "mean_bonds", "max_bonds_p99", "dwell_mean_s",
        "n_events_vit", "attached_median_s", "attached_mean_s", "n_complete", "ll"]
F = F[cols].sort_values(["set", "condition_id", "movie_id"])
F.to_csv(RES / "movie_params.csv", index=False)

# ---------------------------------------------------------------- per condition (bootstrap over movies)
Q = ["kon", "gamma", "bond_life_s", "D_anchor", "alpha", "sh", "mean_bonds", "dwell_mean_s", "attached_median_s",
     "c_end"]


def boot(x, B=4000):
    x = np.asarray(x, float)
    m = rng.choice(x, (B, len(x))).mean(1)
    return x.mean(), np.quantile(m, 0.025), np.quantile(m, 0.975)


rows = []
D = F[F.set == "data"]
for cid, g in D.groupby("condition_id"):
    r = dict(condition_id=cid, n_movies=len(g), **cond.set_index("condition_id").loc[cid].to_dict())
    for q in Q:
        m, lo, hi = boot(g[q])
        r.update({q: m, f"{q}_lo": lo, f"{q}_hi": hi})
    rows.append(r)
C = pd.DataFrame(rows)
C.to_csv(RES / "condition_summary.csv", index=False)

# ---------------------------------------------------------------- P22 vs 9NA (matched known settings)
pairs = [("C06", ["C04", "C09", "C12"], "standard (1x particles, N=6)"),
         ("C02", ["C13"], "6x particles, N=6"),
         ("C14", ["C07"], "1/6x particles, N=6"),
         ("C03", ["C01"], "N=18 (P22 1/6x vs 9NA 1x)")]
rows = []
for p22, nna, label in pairs:
    a, b = D[D.condition_id == p22], D[D.condition_id.isin(nna)]
    for q in ("kon", "gamma", "D_anchor", "mean_bonds"):
        ra = rng.choice(a[q].to_numpy(), (4000, len(a))).mean(1)
        rb = rng.choice(b[q].to_numpy(), (4000, len(b))).mean(1)
        rat = ra / rb
        rows.append(dict(comparison=label, p22=p22, nine_na="+".join(nna), quantity=q, p22_mean=a[q].mean(),
                         nine_na_mean=b[q].mean(), ratio=a[q].mean() / b[q].mean(),
                         ratio_lo=np.quantile(rat, 0.025), ratio_hi=np.quantile(rat, 0.975)))
pd.DataFrame(rows).to_csv(RES / "p22_vs_9na.csv", index=False)

# ---------------------------------------------------------------- bond-number profile over the attached lifetime
rows = []
for r in F[F.set == "data"].itertuples():
    b = pd.read_parquet(RES / "bonds" / f"{r.movie_id}_N{r.N}.parquet")
    g = b.groupby("track_id").frame
    f0, f1 = g.transform("first"), g.transform("last")
    ok = (f0 > 0) & (f1 < r.n_frames - 1) & ((f1 - f0) >= 50)
    u = ((b.frame - f0) / (f1 - f0))[ok]
    bins = np.minimum((u * 20).astype(int), 19)
    prof = b.bonds_mean[ok].groupby(bins).mean()
    for k, val in prof.items():
        rows.append(dict(movie_id=r.movie_id, condition_id=r.condition_id, particle=r.particle, N=r.N,
                         u=(k + 0.5) / 20, mean_bonds=val))
pd.DataFrame(rows).to_csv(RES / "bond_profile.csv", index=False)

with pd.option_context("display.width", 250, "display.max_columns", 40):
    print(C[["condition_id", "particle", "max_multivalency", "rel_particle_conc", "rel_lps_conc", "dt_s", "noise",
             "kon", "kon_lo", "kon_hi", "gamma", "gamma_lo", "gamma_hi", "D_anchor", "alpha", "sh", "mean_bonds",
             "dwell_mean_s", "c_end"]].round(4).to_string())
    print(pd.read_csv(RES / "p22_vs_9na.csv").round(3).to_string())
