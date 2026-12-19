"""Assemble and verify the submission in submission_new/.

    python scripts/make_submission.py

params_data.csv / params_test.csv : kon, koff, kdig, D_anchor from results/stage7/movie_kinetics.csv, in template order
bonds/<movie_id>.csv              : MAP bond numbers from the heterogeneous CT-HMM (written by fit_all_movies.py);
                                    only data/ and test/ movies are kept, example-movie predictions are moved to
                                    results/fits/example_bonds_pred/ for self-scoring.
Checks: every template movie present with finite non-negative values, every track row of every movie answered,
bonds within 1..N. Self-score with public/score.py on the labelled / kinetics example movies.
"""
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from phagekin.config import DATA, RESULTS, ROOT
from phagekin.io import load_kinetics_truth, load_movies, load_tracks

SUB = ROOT / "submission_new"; BON = SUB / "bonds"
EX = RESULTS / "fits" / "example_bonds_pred"; EX.mkdir(parents=True, exist_ok=True)
kin = pd.read_csv(RESULTS / "stage7" / "movie_kinetics.csv").set_index("movie_id")
problems = []

for split in ("data", "test"):
    tpl = pd.read_csv(DATA / f"submission_template_{split}.csv")
    out = tpl[["movie_id"]].copy()
    for k in ("kon", "koff", "kdig", "D_anchor"):
        out[k] = kin.reindex(out["movie_id"])[k].to_numpy()
    bad = out[out[["kon", "koff", "kdig", "D_anchor"]].isna().any(axis=1) |
              (out[["kon", "koff", "kdig", "D_anchor"]] < 0).any(axis=1)]
    if len(bad):
        problems.append(f"{split}: {len(bad)} movies with missing/negative parameters: {bad['movie_id'].tolist()[:5]}")
    out.to_csv(SUB / f"params_{split}.csv", index=False)
    print(f"params_{split}.csv: {len(out)} movies")

# move example predictions out of the submission folder
for split in ("examples_bonds", "examples_kinetics"):
    for m in load_movies(split)["movie_id"]:
        f = BON / f"{m}.csv"
        if f.exists():
            shutil.move(str(f), EX / f.name)

# completeness of bond files
n_ok = 0
for split in ("data", "test"):
    for m in load_movies(split)["movie_id"]:
        f = BON / f"{m}.csv"
        if not f.exists():
            problems.append(f"missing bonds file {m}"); continue
        t = load_tracks(split, m)[["track_id", "frame"]]
        s = pd.read_csv(f)
        mm = t.merge(s, on=["track_id", "frame"], how="left")
        N = int(kin.loc[m, "N"]) if m in kin.index else 6
        if mm["bonds"].isna().any() or len(s) != len(t):
            problems.append(f"{m}: {mm['bonds'].isna().sum()} rows unanswered, {len(s)} vs {len(t)} rows")
        elif mm["bonds"].min() < 1 or mm["bonds"].max() > N:
            problems.append(f"{m}: bonds outside 1..{N}")
        else:
            n_ok += 1
extra = sorted(set(p.stem for p in BON.glob("*.csv")) -
               set(pd.concat([load_movies(s)["movie_id"] for s in ("data", "test")])))
if extra:
    problems.append(f"unexpected files in bonds/: {extra[:5]}")
print(f"bond files complete and valid: {n_ok}/150")
print("PROBLEMS:" if problems else "no problems found", *problems, sep="\n  ")

# self-score on examples with the official scorer
print("\n== self-score: bonds on examples_bonds (truth labels) ==")
subprocess.run([sys.executable, str(DATA / "score.py"), "bonds", str(DATA / "examples_bonds" / "tracks"), str(EX)], check=False)
kt = load_kinetics_truth()
pred = kin.reindex(kt["movie_id"])[["kon", "koff", "kdig", "D_anchor"]].reset_index()
pred.to_csv(RESULTS / "stage7" / "kinetics_examples_pred.csv", index=False)
kt.to_csv(RESULTS / "stage7" / "kinetics_examples_truth.csv", index=False)
print("\n== self-score: parameters on examples_kinetics (in-sample for L_ref calibration!) ==")
subprocess.run([sys.executable, str(DATA / "score.py"), "params", str(RESULTS / "stage7" / "kinetics_examples_truth.csv"),
                str(RESULTS / "stage7" / "kinetics_examples_pred.csv")], check=False)
