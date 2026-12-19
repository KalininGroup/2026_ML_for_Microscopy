"""Constrained assignment: measured formula list + image skeleton -> shortlist.

Every filter is a rule of chemistry applied to the MEASURED formula list.
We never generate formulas; we only remove formulas the image excludes.
That is what makes the reduction factor meaningful.
"""
import math
from formula_db import dbe_neutral, formula_str

# Kind & Fiehn 2007 (BMC Bioinformatics 8:105) "seven golden rules",
# element-ratio ranges covering 99.7% of a 41k-compound reference set.
KF = {"HC": (0.2, 3.1), "OC": (0.0, 1.2), "NC": (0.0, 1.3), "SC": (0.0, 0.8)}


def kind_fiehn_ok(r):
    C = r["C"]
    if C <= 0:
        return False
    if not (KF["HC"][0] <= r["H"] / C <= KF["HC"][1]):
        return False
    if not (KF["OC"][0] <= r["O"] / C <= KF["OC"][1]):
        return False
    if not (KF["NC"][0] <= r["N"] / C <= KF["NC"][1]):
        return False
    if not (KF["SC"][0] <= r.get("S", 0) / C <= KF["SC"][1]):
        return False
    return True


def neutral_forms(r, ion_mode):
    """Return candidate NEUTRAL formulas for a listed row.

    The published lists are ion assignments: in the acetone/chloroform DBE
    tables every single row has odd (H - N), which is impossible for a
    closed-shell neutral. We therefore carry the protonation ambiguity
    explicitly instead of guessing: 'pos' -> neutral is [listed - H],
    'neg' -> neutral is [listed + H], 'either' -> both.
    """
    out = []
    if ion_mode in ("pos", "either"):
        out.append(dict(r, H=r["H"] - 1))
    if ion_mode in ("neg", "either"):
        out.append(dict(r, H=r["H"] + 1))
    if ion_mode == "neutral":
        out.append(dict(r))
    if ion_mode == "raw":          # plumbing null: no chemistry applied
        return [dict(r)]
    return [x for x in out if x["H"] >= 0]


def dbe_core_lower_bound(rings, n_core):
    """Rigorous lower bound on DBE from a benzenoid core seen in the image.

    A Kekule-complete benzenoid with h hexagons and n_core sp2 carbons has
    h rings plus n_core/2 C=C double bonds, so DBE_core = h + n_core/2.
    Any substituent can only add to DBE, never subtract, so this is a
    one-sided bound on the whole molecule: DBE >= h + n_core/2.
    """
    return rings + n_core / 2.0


def shortlist(rows, rings=None, n_core=None, n_side=0, heavy_per_side=3,
              ion_mode="either", use_kind_fiehn=True, core_tol=1,
              allow_metals=False):
    """Apply the image constraints to the measured list. Returns
    (kept rows with their accepted neutral form, stage counts)."""
    stages = []
    cur = list(rows)
    stages.append(("measured list", len(cur)))

    if not allow_metals:
        cur = [r for r in cur if r.get("Na", 0) == r.get("Mg", 0) == r.get("Fe", 0) == 0]
        stages.append(("no metal adduct (imaged species is covalent)", len(cur)))

    if use_kind_fiehn:
        cur = [r for r in cur if kind_fiehn_ok(r)]
        stages.append(("Kind & Fiehn element ratios", len(cur)))

    # expand to neutral forms
    cand = []
    for r in cur:
        for nf in neutral_forms(r, ion_mode):
            if ion_mode == "raw" or (nf["H"] - nf["N"] - nf.get("Na", 0)) % 2 == 0:
                cand.append((r, nf))
    stages.append(("closed-shell neutral form exists", len(cand)))

    if n_core is not None:
        lo = n_core - core_tol
        hi = n_core + core_tol + n_side * heavy_per_side
        cand = [(r, nf) for (r, nf) in cand if lo <= nf["C"] <= hi]
        stages.append(("C in [%d,%d] from imaged core (+%d side groups)"
                       % (lo, hi, n_side), len(cand)))
        hv = hi
        cand = [(r, nf) for (r, nf) in cand
                if nf["C"] + nf["N"] + nf["O"] + nf.get("S", 0) <= hv]
        stages.append(("heavy atoms <= %d (nothing invisible in the image)" % hv,
                       len(cand)))

    if rings is not None and n_core is not None:
        lb = dbe_core_lower_bound(rings, n_core - core_tol)
        cand = [(r, nf) for (r, nf) in cand
                if dbe_neutral(nf["C"], nf["H"], nf["N"]) >= lb]
        stages.append(("DBE >= %.1f (benzenoid core, h=%d)" % (lb, rings),
                       len(cand)))

    # de-duplicate on the neutral formula
    seen = {}
    for (r, nf) in cand:
        seen.setdefault(formula_str(nf), nf)
    stages.append(("unique neutral formulas", len(seen)))
    return seen, stages
