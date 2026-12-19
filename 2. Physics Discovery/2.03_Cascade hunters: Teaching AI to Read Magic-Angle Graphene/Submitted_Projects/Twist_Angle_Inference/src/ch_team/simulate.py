"""Labelled pseudo-experiments with the nuisance truth attached. Shared by A and C.

The organisers hide the instrument parameters of the dev/test items (answers.csv carries only
theta, eps, w0w1, cascade, profile). But the generator is public and renders in ~3.5 ms, so we
can mint our own with full labels: V_cnp, dV_per_nu, c_nl, dE0, gamma_tip and nu_true per column.

That is what makes A measurable - fit the axes on these, score against truth, then apply to dev.
Use a seed disjoint from the organisers' (they used 2026; the test split is a secret seed).
"""
from dataclasses import dataclass
import numpy as np
import cascade_hunters as ch
from cascade_hunters.forward import make_pseudo, params_for, PROFILES, LEVELS, Grid

from .interfaces import AxisFit

MAX_NU_GAP = 0.151          # the dev/test items were rendered with this
GRID = "wong2020-low"


@dataclass
class Labelled:
    """One rendered pseudo-experiment plus everything the organisers hide."""
    pe: dict                 # bias, gate, didv, current - the same keys load_pseudo gives
    axes: AxisFit            # the true axis parameters
    nu_true: np.ndarray      # true filling per surviving gate column
    cascade: str             # generating grid cascade
    level: str
    profile: str
    params: dict             # every instrument parameter

    @property
    def answer(self):
        r = next(r for r in ch.theory_index() if r["name"] == self.cascade)
        return dict(theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], cascade=self.cascade,
                    level=self.level, profile=self.profile)


def _axes_of(p):
    return AxisFit(v_cnp=p["V_cnp"], dv_per_nu=p["dV_per_nu"], c_nl=p["c_nl"],
                   de0=p["dE0"], gamma_tip=p["gamma_tip"])


def draw(n=100, level="hard", profile="miscalibrated", seed=7001, cascades=None, noise=True):
    """n labelled items. seed defaults into a range the organisers did not use."""
    rng = np.random.default_rng(seed)
    names = [r["name"] for r in ch.theory_index()] if cascades is None else list(cascades)
    grid, out = Grid.like(GRID), []
    for _ in range(n):
        name = names[rng.integers(len(names))]
        p = params_for(PROFILES[profile], LEVELS[level], rng, jitter=(0.7, 1.3))
        pe = make_pseudo(ch.load_theory(name), p, grid, rng, max_nu_gap=MAX_NU_GAP, noise=noise)
        out.append(Labelled(pe={k: pe[k] for k in ("bias", "gate", "didv", "current")},
                            axes=_axes_of(p), nu_true=np.asarray(pe["truth"]["nu_true"]),
                            cascade=name, level=level, profile=profile, params=p))
    return out


def draw_mixed(n_per_cell=20, levels=("easy", "medium", "hard"),
               profiles=("noisy-tip", "warm-broad", "miscalibrated", "mixed"), seed=7001):
    """A set shaped like the real test split: every (level, profile) cell."""
    out = []
    for i, lev in enumerate(levels):
        for j, prof in enumerate(profiles):
            out += draw(n_per_cell, lev, prof, seed=seed + 101 * i + 17 * j)
    return out
