# -*- coding: utf-8 -*-
"""Compares the two candidate submissions, v5 (main branch) and v3c (this branch), without using answers.

    P1_DATOS=/path/to/public python3 -I v3c_pablo/comparar.py

Writes v3c_pablo/resultados/comparacion_v5_v3c.csv and prints three things:

1. How much the two submissions differ, per parameter and separating N = 6 from N = 18.
2. kon per condition and its spread across movies of the same condition.
3. The control across conditions: if C08 has 6 times more LPS than C09 (rel_lps_conc), its kon
   should come out 6 times larger. The same with the particle concentrations, which should not
   change kon. This does NOT use examples_kinetics: only conditions.csv, which is given data.

Point 3 is a consistency check, not a measure of the error. The problem statement says that
conditions with the same known settings can differ in the unknown ones, so a
small deviation proves nothing; a large and systematic one does.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
BASE = AQUI.parents[1]
DATOS = Path(os.environ.get("P1_DATOS", str(BASE / "datos")))
TASAS = ["kon", "koff", "kdig", "D_anchor"]

# expected ratios between conditions, from conditions.csv: (a, b, what kon(a)/kon(b) should give)
# kon is defined at c = 1, so rel_lps_conc multiplies it; rel_particle_conc should not change it.
PARES = [("C08", "C09", 6.0), ("C15", "C09", 0.167), ("C13", "C09", 1.0), ("C11", "C09", 1.0),
         ("C10", "C09", 1.0), ("C07", "C09", 1.0), ("C05", "C09", 1.0), ("C02", "C06", 1.0),
         ("C14", "C06", 1.0)]


def leer(carpeta, conj):
    return pd.read_csv(Path(carpeta) / f"params_{conj}.csv").set_index("movie_id")


def dlog(a, b, k):
    """log10(a/b) of column k, only where both are > 0."""
    ok = (a[k] > 0) & (b[k] > 0)
    return np.log10(a[k][ok] / b[k][ok])


def main():
    v5d, v5t = leer(BASE / "v5_hmm/resultados", "data"), leer(BASE / "v5_hmm/resultados", "test")
    v3d, v3t = leer(AQUI / "resultados", "data"), leer(AQUI / "resultados", "test")
    cond = pd.read_csv(DATOS / "conditions.csv").set_index("condition_id")
    mov = pd.read_csv(DATOS / "data/movies.csv").set_index("movie_id").condition_id

    print("== 1. How they differ  (mean of |log10(v3c/v5)|, and signed bias)\n")
    print(f"{'set':9} {'N':>3} {'n':>4}  " + "  ".join(f"{k:>20}" for k in TASAS))
    for conj, v3, v5 in (("data", v3d, v5d), ("test", v3t, v5t)):
        v5 = v5.loc[v3.index]
        if not (v3.n_binders == v5.n_binders).all():
            print("   warning: N differs between the two submissions")
        for N in (6, 18):
            m = v3.n_binders == N
            cel = [f"{dlog(v3[m], v5[m], k).abs().mean():7.3f} ({dlog(v3[m], v5[m], k).mean():+.3f})"
                   for k in TASAS]
            print(f"{conj:9} {N:3d} {int(m.sum()):4d}  " + "  ".join(f"{c:>20}" for c in cel))
    mismo_kdig0 = all(bool(((a.kdig == 0) == (b.loc[a.index].kdig == 0)).all())
                      for a, b in ((v3d, v5d), (v3t, v5t)))
    n0 = int((v3d.kdig == 0).sum()), int((v3t.kdig == 0).sum())
    print(f"\n   movies with kdig = 0 ({n0[0]} in data, {n0[1]} in test): the same in both"
          f" submissions: {mismo_kdig0}")

    print("\n== 2. kon per condition  (geometric mean; sd = log10 spread within"
          " the condition)\n")
    fil = []
    for cid, g in v5d.groupby(mov.reindex(v5d.index)):
        a, b = v3d.loc[g.index], v5d.loc[g.index]
        la, lb = np.log10(a.kon), np.log10(b.kon)
        fil.append(dict(condicion=cid, n=len(g), kon_v3c=10 ** la.mean(), kon_v5=10 ** lb.mean(),
                        sd_v3c=la.std(), sd_v5=lb.std(),
                        rel_lps=cond.rel_lps_conc[cid], rel_part=cond.rel_particle_conc[cid],
                        N=cond.max_multivalency[cid], particula=cond.particle[cid]))
    t = pd.DataFrame(fil).set_index("condicion").sort_index()
    print(t.round(4).to_string())
    print("\n   Movies of one condition are replicates: an sd much larger than the others"
          "\n   signals that the fit goes off in that condition.")

    print("\n== 3. Control across conditions  (kon ratio versus the expected one)\n")
    print(f"{'pair':12} {'expected':>9} {'v3c':>8} {'v5':>8}   {'|log10| v3c':>12} {'|log10| v5':>11}")
    e3, e5 = [], []
    for a, b, esp in PARES:
        r3, r5 = t.kon_v3c[a] / t.kon_v3c[b], t.kon_v5[a] / t.kon_v5[b]
        d3, d5 = abs(np.log10(r3 / esp)), abs(np.log10(r5 / esp))
        e3.append(d3)
        e5.append(d5)
        print(f"{a + ' / ' + b:12} {esp:9.3f} {r3:8.3f} {r5:8.3f}   {d3:12.3f} {d5:11.3f}")
    e3, e5 = np.array(e3), np.array(e5)
    print(f"\n   mean error, all {len(PARES)} pairs:          v3c {e3.mean():.3f}   v5 {e5.mean():.3f}")
    print(f"   mean error, without the LPS pair: v3c {e3[1:].mean():.3f}   v5 {e5[1:].mean():.3f}")
    print("\n   Removing the first pair (C08, the LPS x6 one) reverses the result: all of"
          "\n   v3c's advantage in this control comes from that condition.")

    sal = AQUI / "resultados/comparacion_v5_v3c.csv"
    t.to_csv(sal)
    print(f"\nwritten {sal.relative_to(BASE)}")


if __name__ == "__main__":
    if not (DATOS / "conditions.csv").exists():
        sys.exit(f"cannot find {DATOS}/conditions.csv; set P1_DATOS to the public/ folder")
    main()
