"""Decision rule (D-018): tolerance-box argmax over the 126-cell lattice."""
from ch_team.a_inference import lattice, posterior, box_argmax


def _names_by(theta=None, w=None):
    idx, _ = lattice()
    return {(r["theta"], r["eps"], r["w0w1"]): n for n, r in idx.items()
            if (theta is None or r["theta"] == theta) and (w is None or r["w0w1"] == w)}


def test_lattice_is_126_cells():
    idx, cells = lattice()
    assert len(idx) == 86 and len(cells) == 6 * 7 * 3


def test_temperature_zero_is_matcher_argmax():
    idx, _ = lattice()
    for n in list(idx)[::7]:
        scores = {m: 0.1 for m in idx}
        scores[n] = 0.9
        cell, mass = box_argmax(posterior(scores, 0.0))
        r = idx[n]
        assert cell == (r["theta"], r["eps"], r["w0w1"]) and mass == 1.0


def test_d018_worked_example_prefers_box_over_mode():
    # posterior 0.40 / 0.05 / 0.45 over eps = 5 / 6 / 7 at one (theta, w): mode is eps 7 (box 0.50),
    # eps 6 covers all three (box 0.90).
    by = {}
    for (t, e, w), n in _names_by().items():
        by.setdefault((t, w), {})[e] = n
    (t, w), es = next((k, v) for k, v in by.items() if {5.0, 6.0, 7.0} <= set(v))
    post = {es[5.0]: 0.40, es[6.0]: 0.05, es[7.0]: 0.45}
    cell, mass = box_argmax(post)
    assert cell[1] == 6.0 and cell[2] == w and abs(mass - 0.90) < 1e-9


def test_can_pick_a_cell_with_no_cascade():
    # Two cascades two eps-steps apart with nothing computed between: the midpoint cell covers both.
    idx, cells = lattice()
    have = {(r["theta"], r["eps"], r["w0w1"]) for r in idx.values()}
    by = _names_by()
    for (t, e, w) in cells:
        lo, hi = (t, e - 1, w), (t, e + 1, w)
        if (t, e, w) not in have and lo in by and hi in by:
            cell, mass = box_argmax({by[lo]: 0.5, by[hi]: 0.5})
            assert cell == (t, e, w) and abs(mass - 1.0) < 1e-9
            return
    import pytest
    pytest.skip("no uncomputed cell flanked on the eps axis")
