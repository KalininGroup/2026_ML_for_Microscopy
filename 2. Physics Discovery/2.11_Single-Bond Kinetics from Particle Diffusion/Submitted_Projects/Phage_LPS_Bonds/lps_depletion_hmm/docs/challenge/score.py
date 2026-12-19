"""Scores for the binding-kinetics hackathon.

    python score.py params <answers.csv> <submission.csv>
    python score.py bonds  <truth folder> <submission folder> [answers.csv]

params   one row per movie with movie_id and any of kon, koff, kdig, n_binders, D_anchor.
         Rates and D_anchor: mean absolute log10 error, with a floor (EPS) so a true value of 0
         can be scored; n_binders: share of movies where it is exact. Movies missing from the
         submission count as not answered and are listed. If the answers have a 'set' or
         'leaderboard' column the scores are also given per group.
bonds    one file per movie (<movie_id>.parquet or .txt, tab separated) with track_id, frame,
         bonds. Scored on the positions present in the truth: share exactly right and mean
         absolute error. With answers.csv (organisers) the scores are also given per set and per
         leaderboard half.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

EPS = {"kon": 1e-4, "koff": 1e-4, "kdig": 1e-4, "D_anchor": 1e-3}
LOG_TARGETS = list(EPS)
EXACT_TARGETS = ["n_binders"]


def _read(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t" if path.suffix == ".txt" else ",")


def score_params(answers: pd.DataFrame, sub: pd.DataFrame) -> pd.DataFrame:
    m = answers.merge(sub, on="movie_id", how="left", suffixes=("", "_pred"))
    groups = [("all", np.ones(len(m), bool))]
    for col in ("set", "leaderboard"):
        if col in m:
            groups += [(f"{col}={g}", (m[col] == g).to_numpy()) for g in sorted(m[col].dropna().unique()) if g != ""]
    rows = []
    for name, sel in groups:
        r = {"group": name, "movies": int(sel.sum())}
        for k in LOG_TARGETS + EXACT_TARGETS:
            if k not in answers or f"{k}_pred" not in m:
                continue
            t, p = m.loc[sel, k].astype(float), m.loc[sel, f"{k}_pred"].astype(float)
            ok = p.notna()
            r[f"{k}_answered"] = int(ok.sum())
            if not ok.any():
                continue
            if k in EPS:
                r[f"{k}_mean_abs_log10_err"] = float(np.mean(np.abs(np.log10((p[ok].clip(lower=0) + EPS[k]) /
                                                                              (t[ok] + EPS[k])))))
            else:
                r[f"{k}_share_exact"] = float(np.mean(np.round(p[ok]) == t[ok]))
        rows.append(r)
    missing = sorted(set(answers["movie_id"]) - set(sub["movie_id"]))
    if missing:
        print(f"{len(missing)} movies not in the submission, e.g. {missing[:5]}")
    return pd.DataFrame(rows)


def score_bonds(truth_dir: Path, sub_dir: Path, answers: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    for tf in sorted(p for p in truth_dir.iterdir() if p.suffix in (".parquet", ".txt")):
        t = _read(tf)[["track_id", "frame", "bonds"]]
        mid = tf.stem
        cand = [sub_dir / f"{mid}.parquet", sub_dir / f"{mid}.txt", sub_dir / f"{mid}.csv"]
        sf = next((c for c in cand if c.exists()), None)
        if sf is None:
            rows.append({"movie_id": mid, "positions": len(t), "answered": 0})
            continue
        s = _read(sf)[["track_id", "frame", "bonds"]]
        m = t.merge(s, on=["track_id", "frame"], how="left", suffixes=("", "_pred"))
        ok = m["bonds_pred"].notna()
        d = (m.loc[ok, "bonds_pred"].round() - m.loc[ok, "bonds"]).abs()
        rows.append({"movie_id": mid, "positions": len(t), "answered": int(ok.sum()),
                     "share_exact": float((d == 0).mean()) if ok.any() else np.nan,
                     "mean_abs_err": float(d.mean()) if ok.any() else np.nan})
    per = pd.DataFrame(rows)
    print(per.to_string(index=False))
    groups = [("all", per)]
    if answers is not None:
        per = per.merge(answers[[c for c in ("movie_id", "set", "leaderboard") if c in answers]],
                        on="movie_id", how="left")
        for col in ("set", "leaderboard"):
            if col in per:
                groups += [(f"{col}={g}", per[per[col] == g]) for g in sorted(per[col].dropna().unique()) if g != ""]
    print()
    for name, g in groups:
        w = g["answered"].clip(lower=0)
        if w.sum():
            # positions not answered count as wrong
            right = (g["share_exact"].fillna(0) * w).sum() / g["positions"].sum()
            print(f"{name:22s} share exact {right:.3f} (of all positions), mean abs error "
                  f"{np.average(g['mean_abs_err'].fillna(0), weights=w):.3f} (answered), "
                  f"answered {int(w.sum())} of {int(g['positions'].sum())}")
    return per


def main(argv):
    if len(argv) not in (4, 5) or argv[1] not in ("params", "bonds"):
        print(__doc__)
        return
    if argv[1] == "params":
        res = score_params(pd.read_csv(argv[2]), pd.read_csv(argv[3]))
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(res.to_string(index=False))
    else:
        score_bonds(Path(argv[2]), Path(argv[3]), pd.read_csv(argv[4]) if len(argv) == 5 else None)


if __name__ == "__main__":
    main(sys.argv)
