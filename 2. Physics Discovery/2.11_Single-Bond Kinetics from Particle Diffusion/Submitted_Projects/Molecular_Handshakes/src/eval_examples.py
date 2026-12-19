"""Score the fits on the organisers' ground-truth examples and compare diffusion laws.

Writes
  results/law_comparison.csv          ll, BIC of D_n laws (alpha, 1/n, free) per example movie
  results/examples_bonds_scores.csv   bond-trace scores against the true bonds (examples_bonds)
  results/examples_kinetics_recovery.csv  fitted vs true kon, koff+kdig, D_anchor
  results/examples_true_Dn.csv        D_n measured from the true bonds (constant-bond lag-1 steps)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from metrics import match_events, score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(__import__("os").environ.get("BONDKIN_DATA", ROOT / "data/public"))  # organiser data (Zenodo 24957323)
RES = ROOT / "results"
DATA = DATA_ROOT


def fit(mid, N=6, law="alpha"):
    return json.loads((RES / "fits" / f"{mid}_N{N}_{law}.json").read_text())


rows = []
for s in ("examples_bonds", "examples_kinetics"):
    for mid in pd.read_csv(DATA / s / "movies.csv").movie_id:
        for law in ("inv", "alpha", "free"):
            if not (RES / "fits" / f"{mid}_N6_{law}.json").exists():
                continue
            f = fit(mid, law=law)
            rows.append(dict(movie_id=mid, law=law, ll=f["ll"], k=f["n_params"], n=f["n_steps"],
                             BIC=-2 * f["ll"] + f["n_params"] * np.log(f["n_steps"]),
                             D1=f["D1"], **{f"D{i+1}/D1": d / f["D1"] for i, d in enumerate(f["Dn"])}))
law = pd.DataFrame(rows)
law["dBIC_vs_alpha"] = law.BIC - law.movie_id.map(law[law.law == "alpha"].set_index("movie_id").BIC)
law.to_csv(RES / "law_comparison.csv", index=False)
print(law.round(3).to_string())

# true D_n from the labelled examples
rows = []
for mid in pd.read_csv(DATA / "examples_bonds/movies.csv").movie_id:
    d = pd.read_parquet(DATA / "examples_bonds/tracks" / f"{mid}.parquet").sort_values(["track_id", "frame"])
    x, y, b, fr, t = (d[c].to_numpy() for c in ("x_um", "y_um", "bonds", "frame", "track_id"))
    ok = (t[1:] == t[:-1]) & (fr[1:] - fr[:-1] == 1) & (b[1:] == b[:-1])
    r2 = (x[1:] - x[:-1]) ** 2 + (y[1:] - y[:-1]) ** 2
    Dn = [r2[ok & (b[:-1] == n)].mean() / 4 for n in range(1, 7)]
    rows.append(dict(movie_id=mid, **{f"D{n}": Dn[n - 1] for n in range(1, 7)},
                     **{f"D{n}/D1": Dn[n - 1] / Dn[0] for n in range(1, 7)}))
tD = pd.DataFrame(rows)
# alpha from the true D_n: D1/Dn - 1 = alpha (n-1), least squares through the origin
nn = np.arange(1, 7) - 1
tD["alpha_true_ls"] = [float(((1 / tD.loc[i, [f"D{n}/D1" for n in range(1, 7)]].to_numpy(float) - 1) @ nn) / (nn @ nn))
                       for i in tD.index]
tD.to_csv(RES / "examples_true_Dn.csv", index=False)
print(tD.round(3).to_string())

# bond-trace scores
rows = []
for mid in pd.read_csv(DATA / "examples_bonds/movies.csv").movie_id:
    b = pd.read_parquet(RES / "bonds" / f"{mid}_N6.parquet")
    for col in ("bonds", "bonds_vit"):
        r = score(b.track_id, b.frame, b.bonds_true, b[col])
        rows.append(dict(movie_id=mid, decoder={"bonds": "posterior mode", "bonds_vit": "Viterbi"}[col], **r))
    f = fit(mid)
    rows[-1].update(fit_alpha=f["alpha"])
sc = pd.DataFrame(rows)
sc.to_csv(RES / "examples_bonds_scores.csv", index=False)
print(sc.round(3).to_string())

# kinetics recovery
kin = pd.read_csv(DATA / "examples_kinetics/kinetics.csv")
rows = []
for r in kin.itertuples():
    f = fit(r.movie_id)
    rows.append(dict(movie_id=r.movie_id, kon_true=r.kon, kon_fit=f["kon"],
                     loss_true=r.koff + r.kdig, loss_fit=f["gamma"], koff_true=r.koff, kdig_true=r.kdig,
                     D_true=r.D_anchor, D1_fit=f["D1"], alpha_fit=f["alpha"],
                     D_anchor_fit=f["D1"] / f["alpha"], sh_fit=f.get("sh", 0.0), c_end_fit=f["c"][-1]))
kr = pd.DataFrame(rows)
for k in ("kon", "loss"):
    kr[f"{k}_ratio"] = kr[f"{k}_fit"] / kr[f"{k}_true"]
kr["D_ratio"] = kr.D_anchor_fit / kr.D_true
kr.to_csv(RES / "examples_kinetics_recovery.csv", index=False)
print(kr.round(4).to_string())

# event recall vs the shorter of the two true dwells flanking each true event (posterior-mode
# and Viterbi traces), and precision of inferred events vs their own flanking dwell
from metrics import events  # noqa: E402

def flank(ev_df, tid, fr, bonds):
    """Shorter flanking dwell (frames) of each change in a bond trace."""
    s = pd.DataFrame(dict(t=tid, f=fr, b=bonds))
    chg = np.r_[True, (s.t.values[1:] != s.t.values[:-1]) | (s.b.values[1:] != s.b.values[:-1])]
    seg = np.cumsum(chg)
    g = s.groupby(seg).agg(t=("t", "first"), f0=("f", "first"), f1=("f", "last"))
    g["len"] = g.f1 - g.f0 + 1
    start = g.set_index(["t", "f0"])
    out = []
    for r in ev_df.itertuples():
        i = start.index.get_loc((r.track_id, r.frame))
        k = seg[0] + i  # segment id starting at frame of change
        out.append(min(g.loc[k - 1, "len"], g.loc[k, "len"]))
    return np.array(out)

bins = [1, 3, 5, 10, 20, 40, 10000]
rows = []
for mid in pd.read_csv(DATA / "examples_bonds/movies.csv").movie_id:
    b = pd.read_parquet(RES / "bonds" / f"{mid}_N6.parquet")
    tid, fr = b.track_id.to_numpy(), b.frame.to_numpy()
    te = events(tid, fr, b.bonds_true)
    te["dwell"] = flank(te, tid, fr, b.bonds_true.to_numpy())
    for col in ("bonds", "bonds_vit"):
        pe = events(tid, fr, b[col])
        pe["dwell"] = flank(pe, tid, fr, b[col].to_numpy())
        for lo, hi in zip(bins[:-1], bins[1:]):
            t_sel = te[(te.dwell >= lo) & (te.dwell < hi)]
            p_sel = pe[(pe.dwell >= lo) & (pe.dwell < hi)]
            rec = match_events(t_sel, pe)["recall"] if len(t_sel) else np.nan
            prec = match_events(te, p_sel)["precision"] if len(p_sel) else np.nan
            rows.append(dict(movie_id=mid, decoder=col, dwell_lo_frames=lo, dwell_hi_frames=hi,
                             n_true=len(t_sel), recall=rec, n_pred=len(p_sel), precision=prec))
er = pd.DataFrame(rows)
er.to_csv(RES / "examples_event_vs_dwell.csv", index=False)
print(er.groupby(["decoder", "dwell_lo_frames"])[["n_true", "recall", "n_pred", "precision"]].agg(
    {"n_true": "sum", "recall": "mean", "n_pred": "sum", "precision": "mean"}).round(3))
