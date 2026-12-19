"""Unit and end-to-end checks of the identification pipeline (no test labels are involved)."""
import csv, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import pytest
import cascade_hunters as ch
from cascade_hunters._pseudoexp import make_pseudo, Grid
from cascade_hunters._pseudo_set import params_for, PROFILES, LEVELS
from chid.render import Cascade, gate_to_nu
from chid.fit import table, index_maps, gate_maps, Fitter
from chid.posterior import library, near_matrix, decide, sigmas

ROOT = Path(__file__).resolve().parents[1]


def test_table_matches_bruteforce():
    rng = np.random.default_rng(0)
    X, W = rng.random((40, 5)), rng.random((40, 5)) + 0.1
    B, R = 1 + 0.1 * rng.random(40), rng.random((7, 40))
    C = table(X, W, B, R)
    for j in range(5):
        for i in range(7):
            s = np.linspace(0, 3, 30001)
            v = ((W[:, j, None] * (X[:, j, None] - s[None] * B[:, None] * R[i, :, None]) ** 2).sum(0)).min()
            assert abs(C[j, i] - v) < 1e-5


def test_gate_lookup_matches_direct():
    c = Cascade(ch.theory_index()[3]["name"], {"none": (0, 0, 0)})
    gate = np.linspace(-38, 38, 77)
    maps = gate_maps("hard")[::37]
    IDX = index_maps(c, gate, maps)
    for m, row in zip(maps, IDX):
        assert np.array_equal(row, c.nearest(gate_to_nu(gate, *m)))


def test_decision_rule():
    names, P = library(); cands, near, exact = near_matrix(P)
    k = names.index("th1.04_w0.7_xi10_eps6")
    lp = np.full(len(names), -1e9); lp[k] = 0.0
    pred, pnear, p = decide(lp, P, cands, near, exact)
    assert tuple(pred) == (1.04, 6.0, 0.7) and pnear == pytest.approx(1.0)        # concentrated -> MAP grid point
    k2 = names.index("th1.04_w0.7_xi10_eps8")
    lp[k] = np.log(0.5); lp[k2] = np.log(0.5)
    pred, pnear, _ = decide(lp, P, cands, near, exact)
    assert tuple(pred) == (1.04, 7.0, 0.7) and pnear == pytest.approx(1.0)        # split -> odd eps covers both
    st, se, sw = sigmas(pred, np.exp(lp) / np.exp(lp).sum(), P)
    assert st >= 0.01 and se >= 0.5 and sw >= 0.05


@pytest.mark.parametrize("prof,level,seed", [("mixed", "hard", 31), ("miscalibrated", "hard", 32)])
def test_end_to_end_fresh_simulation(prof, level, seed):
    names = sorted(r["name"] for r in ch.theory_index())
    r = np.random.default_rng(seed)
    name = names[r.integers(len(names))]
    p = params_for(PROFILES[prof], LEVELS[level], r, jitter=(0.7, 1.3))
    pe = make_pseudo(ch.load_theory(name), p, Grid.like("wong2020-low"), r, max_nu_gap=0.151)
    res = Fitter(level).run(pe["didv"], pe["bias"], pe["gate"])
    tot = {n: min(v.values()) for n, v in res["chi2"].items()}
    assert min(tot, key=tot.get) == name


def test_validator(tmp_path):
    sub = ROOT / "results" / "predictions.csv"
    if not sub.exists():
        pytest.skip("predictions not produced yet")
    v = [sys.executable, str(ROOT / "scripts" / "validate_submission.py")]
    assert subprocess.run(v + [str(sub), "--split", "test"]).returncode == 0
    bad = tmp_path / "bad.csv"
    lines = sub.read_text().splitlines()
    bad.write_text("\n".join(lines[:-1] + [lines[1]]) + "\n")                     # duplicate id, one missing
    assert subprocess.run(v + [str(bad), "--split", "test"], capture_output=True).returncode == 1
