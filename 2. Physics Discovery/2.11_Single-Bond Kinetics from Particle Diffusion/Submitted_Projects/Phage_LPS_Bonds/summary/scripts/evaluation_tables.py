# -*- coding: utf-8 -*-
"""Tables behind the head-to-head evaluation of the two submitted solutions (summary/01_method.ipynb).

    python3 summary/scripts/evaluation_tables.py agreement
    P1_DATOS=/path/to/public python3 summary/scripts/evaluation_tables.py examples \
        --v6 salidas/v6_examples --second lps_depletion_hmm/data/processed/posteriors/v4

`agreement` needs no dataset and no answers: it compares the bonds that the two solutions submit, position by
position, in the 150 movies (the zip files of each solution).
    -> summary/data/solutions_agreement.csv      one row per movie
    -> summary/data/solutions_joint_bonds.csv    pooled counts of (bonds of v6, bonds of the second solution)

`examples` scores both solutions on the three movies with known bonds, on the same positions. The truth is read
here and only here, to score.
    --v6      output of `v6_hmm/correr_v6.py examples_bonds --het --escalas-d 9 --salida <dir>`
    --second  bond posteriors of the second solution for the examples (its `scripts/run_fit.py` and
              `scripts/run_decode.py`; one parquet per movie with track_id, frame, k_mode, p_mode)
    -> summary/data/examples_head_to_head.csv    per movie and pooled: accuracy of each, and how often they agree
    -> summary/data/examples_confusion.csv       true bonds against decoded bonds, for each solution
    -> summary/data/examples_calibration.csv     hit rate against stated probability (second solution)
"""
import argparse
import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.csv as pacsv

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
OUT = HERE / "data"
V6 = ROOT / "v6_hmm" / "resultados"
SECOND = ROOT / "lps_depletion_hmm" / "v3c_submission" / "resultados"
BOND_MOVIES = ["8PXAOX", "9HV39E", "BWPU3Z"]


def read_zip(path):
    """{movie_id: (track_id, frame, bonds)} of one bonds_*.zip."""
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.endswith(".csv"):
                t = pacsv.read_csv(io.BytesIO(z.read(name)))
                out[Path(name).stem] = tuple(t[c].to_numpy() for c in ("track_id", "frame", "bonds"))
    return out


def agreement():
    cond = pd.read_csv(OUT / "movie_conditions.csv").set_index("movie_id").condition_id
    rows, joint = [], np.zeros((18, 18), np.int64)
    for subset in ("data", "test"):
        n6 = pd.read_csv(V6 / f"params_{subset}.csv").set_index("movie_id").n_binders
        n2 = pd.read_csv(SECOND / f"params_{subset}.csv").set_index("movie_id").n_binders
        a, b = read_zip(V6 / f"bonds_{subset}.zip"), read_zip(SECOND / f"bonds_{subset}.zip")
        assert set(a) == set(b) == set(n6.index), subset
        for m in n6.index:
            (ta, fa, ka), (tb, fb, kb) = a[m], b[m]
            assert len(ka) == len(kb) and (ta == tb).all() and (fa == fb).all(), m
            np.add.at(joint, (ka - 1, kb - 1), 1)
            rows.append(dict(movie_id=m, set=subset, condition=cond.get(m, ""), N_v6=int(n6[m]), N_second=int(n2[m]),
                             positions=len(ka), agree=float((ka == kb).mean()),
                             within_1=float((np.abs(ka.astype(int) - kb) <= 1).mean()),
                             mean_bonds_v6=float(ka.mean()), mean_bonds_second=float(kb.mean())))
            print(f"{subset} {m}: {rows[-1]['agree']:.3f}", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "solutions_agreement.csv", index=False, float_format="%.5f")
    j = pd.DataFrame([(i + 1, k + 1, joint[i, k]) for i in range(18) for k in range(18) if joint[i, k]],
                     columns=["bonds_v6", "bonds_second", "positions"])
    j.to_csv(OUT / "solutions_joint_bonds.csv", index=False)
    w = t.positions
    print(f"{len(t)} movies, {w.sum():,} positions; same bonds in {np.average(t.agree, weights=w):.4f}, "
          f"within one in {np.average(t.within_1, weights=w):.4f}; same N in {(t.N_v6 == t.N_second).sum()} movies")


def examples(v6_dir, second_dir):
    data = Path(os.environ["P1_DATOS"])
    head, conf, cal = [], [], []
    pooled = []
    for m in BOND_MOVIES:
        truth = pd.read_parquet(data / "examples_bonds" / "tracks" / f"{m}.parquet", columns=["track_id", "frame", "bonds"])
        a = pd.read_parquet(Path(v6_dir) / "examples_bonds" / "bonds" / f"{m}.parquet")[["track_id", "frame", "mediana"]]
        b = pd.read_parquet(Path(second_dir) / "examples_bonds" / f"{m}.parquet")[["track_id", "frame", "k_mode", "p_mode"]]
        q = truth.merge(a, on=["track_id", "frame"], validate="one_to_one").merge(b, on=["track_id", "frame"], validate="one_to_one")
        assert len(q) == len(truth), m
        q = q.rename(columns={"bonds": "truth", "mediana": "v6", "k_mode": "second"}).astype({"truth": int, "v6": int, "second": int})
        q["movie_id"] = m
        pooled.append(q)
    pooled = pd.concat(pooled, ignore_index=True)
    for m, q in [*pooled.groupby("movie_id"), ("all", pooled)]:
        ok6, ok2 = q.v6 == q.truth, q.second == q.truth
        head.append(dict(movie_id=m, positions=len(q),
                         exact_v6=ok6.mean(), exact_second=ok2.mean(),
                         within_1_v6=((q.v6 - q.truth).abs() <= 1).mean(), within_1_second=((q.second - q.truth).abs() <= 1).mean(),
                         mae_v6=(q.v6 - q.truth).abs().mean(), mae_second=(q.second - q.truth).abs().mean(),
                         same_answer=(q.v6 == q.second).mean(), both_right=(ok6 & ok2).mean(),
                         only_v6_right=(ok6 & ~ok2).mean(), only_second_right=(~ok6 & ok2).mean(),
                         both_wrong=(~ok6 & ~ok2).mean(), both_wrong_same_answer=(~ok6 & ~ok2 & (q.v6 == q.second)).mean()))
    for model in ("v6", "second"):
        c = pooled.groupby(["truth", model]).size().rename("positions").reset_index().rename(columns={model: "decoded"})
        conf.append(c.assign(model=model))
    bins = np.linspace(0, 1, 11)
    pooled["bin"] = np.clip(np.digitize(pooled.p_mode, bins) - 1, 0, 9)
    g = pooled.assign(hit=pooled.second == pooled.truth).groupby("bin")
    cal = g.agg(mean_probability=("p_mode", "mean"), hit_rate=("hit", "mean"), positions=("hit", "size")).reset_index()
    pd.DataFrame(head).to_csv(OUT / "examples_head_to_head.csv", index=False, float_format="%.5f")
    pd.concat(conf)[["model", "truth", "decoded", "positions"]].to_csv(OUT / "examples_confusion.csv", index=False)
    cal.to_csv(OUT / "examples_calibration.csv", index=False, float_format="%.5f")
    print(pd.DataFrame(head).round(4).T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["agreement", "examples"])
    ap.add_argument("--v6", default=str(ROOT / "salidas" / "v6_examples"))
    ap.add_argument("--second", default=str(ROOT / "lps_depletion_hmm" / "data" / "processed" / "posteriors" / "v4"))
    a = ap.parse_args()
    agreement() if a.what == "agreement" else examples(a.v6, a.second)
