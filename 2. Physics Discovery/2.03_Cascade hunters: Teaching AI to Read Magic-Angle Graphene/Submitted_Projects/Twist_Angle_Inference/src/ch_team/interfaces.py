"""The contract. Frozen in hour one so A, B, C and D can build against stubs in parallel.

Do not change a signature here without telling the other three. Implementations live in
nuisance.py (A), features.py (B), inference.py (C), realdata.py (D); this module holds only
the data types that cross between them.

Conventions are taken from the generator (cascade_hunters._pseudoexp), not invented:
  gate map   V_g = V_cnp + nu*dV_per_nu + c_nl*nu^2          (inverse: gate_to_nu)
  bias shift the spectrum is evaluated at  V - dE0 - gamma_tip*nu
All maps are (n_bias, n_gate), bias in mV, gate in V, didv in nS.
"""
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from cascade_hunters._pseudoexp import gate_to_nu

NOMINAL_DV = 9.5          # V per unit nu: the calibration participants are *told*, and what the baseline assumes
PARAMS = ("theta", "eps", "w0w1")


# ----------------------------------------------------------------------------- A: nuisance
@dataclass(frozen=True)
class AxisFit:
    """Person A's output: the axis correction for one pseudo-experiment.

    Defaults are exactly the baseline's assumption (no CNP offset, nominal lever arm, no bias
    offset), so `AxisFit()` reproduces baseline behaviour and is a valid null for A/B testing.

    Truth ranges, from _pseudo_set.FAMILIES at level x2 (hard), each x U(0.7, 1.3) with random sign:
        v_cnp      +- 1.0 V          dv_per_nu  9.5 * (1 +- 0.06)
        c_nl       +- 0.1 V per nu^2 (1.6 V at nu = 4)
        de0        +- 1.0 meV        gamma_tip  +- 1.0 meV per nu
    """
    v_cnp: float = 0.0
    dv_per_nu: float = NOMINAL_DV
    c_nl: float = 0.0
    de0: float = 0.0
    gamma_tip: float = 0.0
    sigma: Optional[dict] = None       # optional per-field 1-sigma, for C's error propagation

    def nu(self, gate):
        """Filling of each gate column under this fit (inverts the quadratic gate map)."""
        return gate_to_nu(np.asarray(gate, float), self.v_cnp, self.dv_per_nu, self.c_nl)

    def true_bias(self, bias, nu):
        """Energy grid (n_bias, n_gate) that each pixel actually samples: V - dE0 - gamma_tip*nu."""
        return np.asarray(bias, float)[:, None] - self.de0 - self.gamma_tip * np.asarray(nu, float)[None, :]


def fit_axes(pe) -> AxisFit:                                    # implemented in nuisance.py
    raise NotImplementedError("A: ch_team.nuisance.fit_axes")


# ----------------------------------------------------------------------------- B: features
@dataclass(frozen=True)
class Features:
    """Person B's output: cascade descriptors, comparable between theory and experiment.

    `vector` is what C's matcher consumes and must have a fixed length and order across every
    call; `names` labels it; `parts` keeps the human-readable pieces for B's task-1 figures.
    """
    vector: np.ndarray
    names: tuple = ()
    parts: dict = field(default_factory=dict)   # e.g. pinned_windows, resets, branch_energies

    def __post_init__(self):
        if self.names and len(self.names) != len(self.vector):
            raise ValueError("names and vector disagree in length")


def features(didv, bias, nu) -> Features:                        # implemented in features.py
    """Features of one map. `nu` is per gate column, from AxisFit.nu(gate) - never V_g/9.5."""
    raise NotImplementedError("B: ch_team.features.features")


# ----------------------------------------------------------------------------- C: inference
@dataclass(frozen=True)
class Prediction:
    """Person C's output for one item. theta [deg], eps, w0w1; sigmas are scored via 2-sigma coverage."""
    theta: float
    eps: float
    w0w1: float
    theta_sigma: Optional[float] = None
    eps_sigma: Optional[float] = None
    w0w1_sigma: Optional[float] = None
    posterior: Optional[dict] = None        # cascade name -> weight, for diagnostics
    cascade: Optional[str] = None

    def row(self, pid):
        """Submission row. Column names are fixed by the organisers' scorer."""
        r = dict(id=pid, theta=self.theta, eps=self.eps, w0w1=self.w0w1)
        for k in ("theta_sigma", "eps_sigma", "w0w1_sigma"):
            if getattr(self, k) is not None:
                r[k] = getattr(self, k)
        return r


def predict(pe) -> Prediction:                                   # implemented in inference.py
    """Full pipeline on one loaded pseudo-experiment: axes -> features -> posterior."""
    raise NotImplementedError("C: ch_team.inference.predict")
