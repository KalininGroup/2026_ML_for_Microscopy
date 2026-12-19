"""Measured formula lists from the FT-ICR MS half of the Zenodo record.

Zenodo 10.5281/zenodo.18891055 (CC BY 4.0), supplemental data for
Frye-Jones et al., Planet. Sci. J. 7, 213 (2026).

No number in this module is invented: every count is read from a file in
data/zenodo/ and written to results/.
"""
import csv, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, os.pardir, "data", "zenodo")
RES = os.path.join(HERE, os.pardir, "results")


def dbe_neutral(C, H, N):
    """Double-bond equivalents of a NEUTRAL closed-shell CcHhNnOoSs species.
    O and S are divalent and do not enter. Standard rings-plus-pi-bonds."""
    return C - H / 2.0 + N / 2.0 + 1.0


def load_dbe_table(fraction):
    """Read Formulas-CnHnNnOn-DBE-<fraction>.txt -> list of dicts.
    Columns in the file header are '#C #H #N #O # DBE' (tab separated)."""
    path = os.path.join(DATA, "Formulas-CnHnNnOn-DBE-%s.txt" % fraction)
    rows = []
    with open(path) as fh:
        header = fh.readline()
        for line in fh:
            p = line.split()
            if len(p) != 5:
                continue
            C, H, N, O, D = (int(x) for x in p)
            rows.append({"C": C, "H": H, "N": N, "O": O, "S": 0,
                         "DBE_file": D})
    if not rows:
        raise SystemExit("FATAL: no rows parsed from %s" % path)
    return rows, header.strip()


def load_combined_csv(name):
    """Read <name>_combined_formulas_final[_negESI].csv -> list of dicts."""
    path = os.path.join(DATA, name)
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            rows.append({k: int(r[k]) for k in
                         ("C", "H", "N", "O", "S", "Na", "Mg", "Fe")})
    if not rows:
        raise SystemExit("FATAL: no rows parsed from %s" % path)
    return rows


def formula_str(r):
    s = ""
    for el in ("C", "H", "N", "O", "S", "Na", "Mg", "Fe"):
        n = r.get(el, 0)
        if n:
            s += el + (str(n) if n > 1 else "")
    return s
