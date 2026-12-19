"""Instrument (nuisance) parameters as a bounded vector for the optimisers.

The generator (`_pseudoexp.make_pseudo`) takes a dict. The fit works on a vector q of 13 scaled entries:

    index  name        physical value                     family (see _pseudo_set.FAMILIES)
    0      V_cnp       q * 1.0 V                          gate calibration
    1      dV          dV_per_nu = 9.5 V * (1 + 0.01 q)   gate calibration (lever arm, in % of nominal)
    2      c_nl        q * 0.1 V per nu^2                 gate nonlinearity
    3      dE0         q * 1.0 meV                        bias offset
    4      gamma_tip   q * 1.0 meV per nu                 tip gating
    5      kappa       q * 0.3                            transmission background
    6      c1          q * 2e-3 1/meV                     tip DOS, linear
    7      c2          q * 1e-5 1/meV^2                   tip DOS, quadratic
    8      T_exp       q * 5 K                            energy resolution
    9      V_mod       q * 2.5 mV                         energy resolution
    10     sigma_E     q * 2 meV                          energy resolution
    11     sigma_nu    q * 0.05                           filling inhomogeneity
    12     r_cf        q * 0.2                            c weight at the tip (capped at 0.3 by the generator)

Bounds cover every value the official set can draw at level "hard" (x2 nominal, jitter up to 1.3), with margin.
The noise families (white, floor, 1/f, column jitter, glitches) are not fitted: the current channel carries none of
the additive ones, and the multiplicative ones are a per-column scale that is profiled out in closed form.
"""
import numpy as np
from .._pseudoexp import nuisance_off

DV = 9.5
KEYS = ("V_cnp", "dV", "c_nl", "dE0", "gamma_tip", "kappa", "c1", "c2", "T_exp", "V_mod", "sigma_E", "sigma_nu", "r_cf")
SCALE = dict(V_cnp=1.0, dV=0.01, c_nl=0.1, dE0=1.0, gamma_tip=1.0, kappa=0.3, c1=2e-3, c2=1e-5, T_exp=5.0,
             V_mod=2.5, sigma_E=2.0, sigma_nu=0.05, r_cf=0.2)
#            V_cnp  dV  c_nl dE0 gam kap  c1  c2  T   Vm  sE  snu r_cf
LO = np.array([-3.0, -12, -3, -3, -3, -3, -3, -3, 0, 0, 0, 0, 0.0])
HI = np.array([3.0, 12, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1.5])
GATE = (0, 1, 2)                 # entries that act only through the choice of the nearest theory filling
CONT = tuple(i for i in range(len(KEYS)) if i not in GATE)
BROAD = (8, 9, 10, 11, 12)       # broadening-like entries, which have local minima: they get several starts

# starting points of the broadening-like entries (weak, strong); everything else starts at nominal (0)
STARTS = {"weak": np.r_[np.zeros(8), [0.02, 0.02, 0.02, 0.02], 0.02],
          "strong": np.r_[np.zeros(8), [1.2, 1.2, 1.2, 1.2], 1.0]}


def to_params(q):
    """Vector -> parameter dict accepted by make_pseudo (all noise switched off)."""
    p = nuisance_off()
    for i, k in enumerate(KEYS):
        if k == "dV":
            p["dV_per_nu"] = DV * (1 + SCALE["dV"] * q[i])
        else:
            p[k] = float(q[i] * SCALE[k])
    p["r_cf"] = min(p["r_cf"], 0.3)
    return p


def to_vector(p):
    """Parameter dict -> vector (inverse of to_params, noise entries dropped)."""
    q = np.zeros(len(KEYS))
    for i, k in enumerate(KEYS):
        q[i] = (p["dV_per_nu"] / DV - 1) / SCALE["dV"] if k == "dV" else p.get(k, 0.0) / SCALE[k]
    return q


def clip(q):
    return np.clip(q, LO, HI)
