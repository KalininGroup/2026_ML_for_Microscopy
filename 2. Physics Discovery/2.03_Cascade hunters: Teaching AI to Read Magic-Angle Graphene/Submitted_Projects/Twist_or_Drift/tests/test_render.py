"""The fast renderer must reproduce the official noiseless forward model up to a per-column scale and tau(V)."""
import numpy as np, pytest
import cascade_hunters as ch
from cascade_hunters._pseudoexp import make_pseudo, Grid
from cascade_hunters._pseudo_set import params_for, PROFILES, LEVELS
from chid.render import Cascade, gate_to_nu


@pytest.mark.parametrize("prof,level,seed", [("mixed", "hard", 1), ("miscalibrated", "medium", 2), ("warm-broad", "easy", 3), ("noisy-tip", "hard", 4)])
def test_render_matches_generator(prof, level, seed):
    name = ch.theory_index()[seed * 7]["name"]
    r = np.random.default_rng(seed)
    p = params_for(PROFILES[prof], LEVELS[level], r, jitter=(0.7, 1.3))
    pe = make_pseudo(ch.load_theory(name), p, Grid.like("wong2020-low"), r, max_nu_gap=0.151, noise=False)
    c = Cascade(name, {"k": (p["T_exp"], p["V_mod"], p["sigma_E"])})
    nu = gate_to_nu(pe["gate"], p["V_cnp"], p["dV_per_nu"], p["c_nl"])
    M = c.render(pe["bias"], nu, "k", p["r_cf"], p["sigma_nu"], p["dE0"], p["gamma_tip"])
    V = pe["bias"]
    tau = np.clip(np.exp(p["kappa"] * V / 100.0) * (1 + p["c1"] * V + p["c2"] * V ** 2), 1e-3, None)
    M = M * tau[:, None]
    X = pe["didv"]
    s = (X * M).sum(0) / (M * M).sum(0)
    rel = np.abs(X - s * M).max() / np.abs(X).max()
    assert rel < 2e-3, rel
