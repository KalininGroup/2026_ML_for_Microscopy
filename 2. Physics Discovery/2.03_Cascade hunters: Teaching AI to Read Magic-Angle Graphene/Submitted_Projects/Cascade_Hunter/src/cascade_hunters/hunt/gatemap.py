"""Gate map (V_cnp, lever arm, c_nl) by exhaustive search on a lookup table.

The gate map acts only through the choice of the nearest theory filling for each column: the objective is a
staircase in these three parameters and its gradient is zero almost everywhere, so gradient methods and Nelder-Mead
do not move them (test G2 in checks.py). Instead:

1. With the other parameters fixed, render the model column of every theory filling once (`Operator.bank`) and
   tabulate E[j, i] = misfit of observed column j against filling i (objective.table).
2. For every (V_cnp, lever, c_nl) on a grid, the columns' fillings follow from the gate map; the objective is a sum of
   table lookups. ~200 000 maps cost a few hundred milliseconds.
3. Refine around the best cells with the exact operator (tip gating and nu smearing, which the table ignores).
"""
import numpy as np
from .nuisance import SCALE, DV, to_params
from .objective import table, misfit_columns

COARSE = dict(V_cnp=np.arange(-2.0, 2.0001, 0.05), lever=np.arange(-9.0, 9.0001, 0.25) / 100,
              c_nl=np.arange(-0.16, 0.16001, 0.01))


def _nu(gate, vc, dv, cn):
    """Fillings for gate (n_col,) and arrays vc (n_vc,), scalar dv, cn -> (n_vc, n_col)."""
    G = gate[None, :] - vc[:, None]
    if abs(cn) < 1e-12:
        return G / dv
    return (-dv + np.sqrt(np.maximum(dv * dv + 4 * cn * G, 0.0))) / (2 * cn)


def table_search(op, y, gate, q, grid=COARSE, keep=8, channel="current", tau_coef=None):
    """Best `keep` gate maps (V_cnp, dV_per_nu, c_nl) by table lookup, with the rest of q fixed. Returns list of
    (objective, vc, dv, cn), best first."""
    p = to_params(q)
    cur, didv = op.bank(p, tau_coef)
    E = table(y, cur if channel == "current" else didv)                                                # (n_col, n_nu)
    cols = np.arange(len(gate))[None, :]
    best = []
    for cn in grid["c_nl"]:
        for lv in grid["lever"]:
            dv = DV * (1 + lv)
            idx = op.nearest(_nu(gate, grid["V_cnp"], dv, cn))
            tot = E[cols, idx].sum(1)
            k = np.argsort(tot)[:keep]
            best.extend((float(tot[i]), float(grid["V_cnp"][i]), float(dv), float(cn)) for i in k)
    best.sort(key=lambda t: t[0])
    out, seen = [], set()
    for b in best:                                                   # drop near-duplicates
        key = (round(b[1], 2), round(b[2], 2), round(b[3], 3))
        if key not in seen:
            seen.add(key); out.append(b)
        if len(out) >= keep:
            break
    return out


def set_gate(q, vc, dv, cn):
    q = q.copy()
    q[0] = vc / SCALE["V_cnp"]; q[1] = (dv / DV - 1) / SCALE["dV"]; q[2] = cn / SCALE["c_nl"]
    return q


def exact_objective(op, y, gate, q, channel="current", tau_coef=None):
    return float(misfit_columns(y, op.render(to_params(q), gate, tau_coef)[channel]).sum())


def refine(op, y, gate, q, cands, steps=(0.05, 0.0025, 0.01), n=2, channel="current", tau_coef=None):
    """Local exhaustive refinement of the gate map with the exact operator around each candidate cell.
    steps: half-widths (V_cnp [V], lever [fraction], c_nl [V]) of a (2n+1)^3 local grid."""
    best = (np.inf, q)
    for _, vc, dv, cn in cands:
        for a in np.linspace(-steps[0], steps[0], 2 * n + 1):
            for b in np.linspace(-steps[1], steps[1], 2 * n + 1):
                for c in np.linspace(-steps[2], steps[2], 2 * n + 1):
                    qq = set_gate(q, vc + a, dv * (1 + b), cn + c)
                    o = exact_objective(op, y, gate, qq, channel, tau_coef)
                    if o < best[0]:
                        best = (o, qq)
    return best
